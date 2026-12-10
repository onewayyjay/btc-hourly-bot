import math
import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE = 'https://api.exchange.coinbase.com/products/BTC-USD'

def models(c, price, target, minutes):
    r = np.log(c).diff().dropna()
    sigma = float(r.tail(120).std())
    moves = [float(np.log(c.iloc[-1]/c.iloc[-1-n])) for n in (1,5,15,30,60)]
    ema9, ema21 = [c.ewm(span=n, adjust=False).mean() for n in (9,21)]
    votes = [int(np.sign(x)) for x in moves] + [int(np.sign(ema9.iloc[-1]-ema21.iloc[-1]))]
    score = sum(votes)
    drift = .25*(.5*moves[1]/5+.3*moves[2]/15+.2*moves[3]/30)
    projected = price*math.exp(drift*minutes)
    p = None if sigma<=0 or minutes<=0 else .5*(1+math.erf(math.log(price/target)/(sigma*math.sqrt(minutes)*math.sqrt(2))))
    return moves, ema9, ema21, score, projected, p, sigma

@st.cache_data(ttl=8, show_spinner=False)
def fetch():
    a=requests.get(BASE+'/candles',params={'granularity':60},timeout=10); a.raise_for_status()
    b=requests.get(BASE+'/ticker',timeout=10); b.raise_for_status()
    now=pd.Timestamp.now(tz='UTC'); tick=b.json()
    df=pd.DataFrame(a.json(),columns=['time','low','high','open','close','volume'])
    df['time']=pd.to_datetime(df.time,unit='s',utc=True)
    df=df.sort_values('time').drop_duplicates('time').set_index('time')
    df=df[df.index+pd.Timedelta(minutes=1)<=now]
    if len(df)<121 or not (df.index.to_series().diff().dropna().tail(120)==pd.Timedelta(minutes=1)).all() or (now-df.index[-1]).total_seconds()>150:
        raise ValueError('Missing or stale candles')
    price=float(tick['price'])
    if abs((now-pd.Timestamp(tick['time'])).total_seconds())>60 or not math.isfinite(price) or price<=0 or not np.isfinite(df.close).all() or (df.close<=0).any():
        raise ValueError('Invalid or stale prices')
    return df,price

import json, threading, time, sqlite3, os, logging
SCALPER_LOG = logging.getLogger("btc_scalper")
from collections import deque
import websocket

def liquidity_sweep(trades, now):
    """Detect a recent sweep/reclaim of the preceding five-minute trade range.
    Uses Coinbase executed prices only, not inferred stop orders.
    """
    out={}
    if not trades or not 0 <= now-trades[-1][0] <= 10: return out
    if trades[0][0]>now-330: return out
    base=[x for x in trades if now-330<=x[0]<now-30]
    recent=[x for x in trades if now-30<=x[0]<=now]
    if len(base)<30 or len(recent)<10: return out
    hi=max(x[1] for x in base); lo=min(x[1] for x in base)
    if hi<=lo or lo<=0: return out
    out.update(sweep_high=hi,sweep_low=lo,sweep_signal=0)
    # Require a two-basis-point breach and a one-basis-point reclaim.
    upper=[x for x in recent if x[1]>=hi*1.0002]
    lower=[x for x in recent if x[1]<=lo*.9998]
    last=recent[-1][1]; volume=sum(x[2] for x in recent)
    imbalance=sum(x[2]*x[3] for x in recent)/volume if volume>0 else 0
    if lower and not upper and last>=lo*1.0001 and recent[-1][0]>lower[-1][0]:
        out['sweep_signal']=1; out['sweep_confirmed']=int(imbalance>.10)
    elif upper and not lower and last<=hi*.9999 and recent[-1][0]>upper[-1][0]:
        out['sweep_signal']=-1; out['sweep_confirmed']=int(imbalance<-.10)
    return out

def pressure_intelligence(trades, now, started):
    """Executed taker pressure, using exchange event times and BTC volume."""
    out={}
    if not started or not trades or not 0 <= now-trades[-1][0] <= 3: return out
    windows=(1,5,15,30,60,300)
    buys=[0.]*6; sells=[0.]*6; counts=[0]*6; first=[None]*6; last=[None]*6
    previous_buy=previous_sell=0.
    for t,p,q,side in trades:
        age=now-t
        if age<0 or age>300: continue
        if 5<age<=10:
            if side==1: previous_buy+=q
            else: previous_sell+=q
        for i,n in enumerate(windows):
            if age<=n:
                if side==1: buys[i]+=q
                else: sells[i]+=q
                counts[i]+=1
                if first[i] is None: first[i]=p
                last[i]=p
    for i,n in enumerate(windows):
        total=buys[i]+sells[i]
        if now-started<n or trades[0][0]>now-n or counts[i]<2 or total<=0: continue
        out[f'pressure_buy_{n}']=buys[i]; out[f'pressure_sell_{n}']=sells[i]
        out[f'pressure_ratio_{n}']=(buys[i]-sells[i])/total
        out[f'pressure_count_{n}']=counts[i]
        out[f'pressure_move_{n}']=math.log(last[i]/first[i])*10000
    prev=previous_buy+previous_sell
    if prev>0 and now-started>=10 and trades[0][0]<=now-10 and 'pressure_ratio_5' in out:
        old=(previous_buy-previous_sell)/prev
        out['pressure_acceleration']=out['pressure_ratio_5']-old
        out['pressure_reversal']=int(abs(old)>=.3 and abs(out['pressure_ratio_5'])>=.3 and old*out['pressure_ratio_5']<0)
    if all(f'pressure_ratio_{n}' in out for n in (5,15,30,60)) and out['pressure_count_30']>=10 and out['pressure_count_60']>=20:
        a,b,c,d=[out[f'pressure_ratio_{n}'] for n in (5,15,30,60)]
        move=out['pressure_move_30']; volume=out['pressure_buy_30']+out['pressure_sell_30']
        # A price/flow mismatch is an absorption candidate, not proof of hidden liquidity.
        absorption=abs(c)>=.45 and abs(move)<=1 and volume>=.1
        divergence=abs(c)>=.3 and abs(move)>=1 and c*move<0
        exhaustion=abs(d)>=.35 and abs(a)<.15
        out.update(pressure_absorption=int(absorption),pressure_divergence=int(divergence),pressure_exhaustion=int(exhaustion))
        signal=.15*a+.20*b+.35*c+.30*d
        # Avoid chasing flow when price fails to confirm; do not assume a reversal.
        if absorption or divergence: signal=0.
        elif exhaustion or out.get('pressure_reversal'): signal*=.5
        out['pressure_signal']=float(np.clip(signal,-1,1))
    return out

class LiveV35:
    def __init__(self):
        self.changed=threading.Condition(); self.revision=0
        self.lock=threading.Lock(); self.trades=deque(maxlen=30000); self.oracle=None; self.connected_since=0; self.bids={}; self.asks={}; self.book_time=0; self.book_ready=False
        self.oracle_status='Connecting'; self.oracle_reconnects=0
        threading.Thread(target=self.loop,args=('coinbase',),daemon=True).start()
        threading.Thread(target=self.oracle_loop,daemon=True).start()
    def notify(self):
        with self.changed:
            self.revision+=1; self.changed.notify_all()
    def loop(self,kind):
        url='wss://ws-feed.exchange.coinbase.com' if kind=='coinbase' else 'wss://ws-live-data.polymarket.com'
        def opened(ws):
            if kind=='coinbase':
                with self.lock: self.trades.clear(); self.connected_since=time.time(); self.bids.clear(); self.asks.clear(); self.book_ready=False; self.book_time=0
                ws.send(json.dumps({'type':'subscribe','product_ids':['BTC-USD'],'channels':['matches','heartbeat','level2']}))
            else:
                ws.send(json.dumps({'action':'subscribe','subscriptions':[{'topic':'crypto_prices_chainlink','type':'*','filters':json.dumps({'symbol':'btc/usd'})}]}))
        def message(ws,raw):
            try:
                d=json.loads(raw)
                if kind=='coinbase' and d.get('product_id')=='BTC-USD' and d.get('type') in ('snapshot','l2update'):
                    with self.lock:
                        if d['type']=='snapshot':
                            self.bids={float(p):float(q) for p,q in d['bids']}; self.asks={float(p):float(q) for p,q in d['asks']}; self.book_ready=True
                        elif self.book_ready:
                            for side,p,q in d['changes']:
                                book=self.bids if side=='buy' else self.asks; p,q=float(p),float(q)
                                if q==0: book.pop(p,None)
                                else: book[p]=q
                        self.book_time=time.time()
                    self.notify()
                elif kind=='coinbase' and d.get('type')=='match'  and d.get('product_id')=='BTC-USD':
                    t=pd.Timestamp(d['time']).timestamp(); p=float(d['price']); q=float(d['size']); side=d['side']
                    if side not in ('buy','sell') or not all(map(math.isfinite,(t,p,q))) or p<=0 or q<=0: return
                    with self.lock: self.trades.append((t,p,q,1 if side=='sell' else -1))
                    self.notify()
                elif kind=='oracle' and d.get('topic')=='crypto_prices_chainlink':
                    v=d['payload']; p=float(v['value']); t=float(v['timestamp'])/1000
                    if v.get('symbol','').lower()=='btc/usd' and p>0 and math.isfinite(p) and math.isfinite(t):
                        with self.lock:
                            if self.oracle is None or t>=self.oracle[0]: self.oracle=(t,p)
                        self.notify()
            except (ValueError,TypeError,KeyError,AttributeError): pass
        while True:
            try:
                ws=websocket.WebSocketApp(url,on_open=opened,on_message=message)
                # RTDS requires application-level PING messages.
                stop=threading.Event()
                def ping():
                    while not stop.wait(5):
                        try:
                            if ws.sock and ws.sock.connected: ws.send('PING')
                        except Exception: break
                if kind=='oracle': threading.Thread(target=ping,daemon=True).start()
                try: ws.run_forever(ping_interval=20,ping_timeout=10)
                finally:
                    stop.set()
                    if kind=='coinbase':
                        with self.lock: self.book_ready=False; self.connected_since=0
            except Exception: pass
            time.sleep(3)
    def oracle_loop(self):
        keys=[os.environ.get(k,'') for k in ('POLY_CLOB_API_KEY','POLY_CLOB_SECRET','POLY_CLOB_PASSPHRASE','CHAINLINK_API_KEY')]
        modern=all(keys)
        mode='PolyBolt' if modern else 'Legacy RTDS (new feed credentials not configured)'
        url='wss://ws-live-v2.polymarket.com/ws' if modern else 'wss://ws-live-data.polymarket.com'
        def status(msg):
            with self.lock: self.oracle_status=mode+' | '+msg
        while True:
            stop=threading.Event(); opened_at=[time.monotonic()]; advanced=[opened_at[0]]
            with self.lock: self.oracle=None; self.oracle_reconnects+=1
            status('Connecting')
            def opened(ws):
                opened_at[0]=advanced[0]=time.monotonic()
                status('Authenticating' if modern else 'Subscribed / awaiting price')
                if modern:
                    ws.send(json.dumps({'op':'auth','rid':'a1','auth':dict(zip(('apiKey','secret','passphrase'),keys[:3])),'chainlink_api_key':keys[3]}))
                else:
                    ws.send(json.dumps({'action':'subscribe','subscriptions':[{'topic':'crypto_prices_chainlink','type':'*','filters':json.dumps({'symbol':'btc/usd'})}]}))
            def message(ws,raw):
                try:
                    d=json.loads(raw)
                    if not isinstance(d,dict): return
                    if modern and (d.get('op')=='authed' or d.get('type')=='authed'):
                        ws.send(json.dumps({'op':'subscribe','rid':'s1','subscriptions':[{'channel':'price.crypto','filter':{'symbol':'btcusd','provider':'chainlink'}}]})); status('Subscribed / awaiting price'); return
                    if modern:
                        if d.get('channel')!='price.crypto': return
                        v=d['payload']
                        if v.get('source')!='chainlink' or v.get('symbol')!='btcusd': return
                    else:
                        if d.get('topic')!='crypto_prices_chainlink': return
                        v=d['payload']
                        if v.get('symbol','').lower()!='btc/usd': return
                    points=v.get('data') if isinstance(v.get('data'),list) else [v]
                    for point in points:
                        t=float(point['timestamp'])/1000; p=float(point.get('full_accuracy_value',point.get('value')))
                        if not math.isfinite(p) or p<=0 or not 0<=time.time()-t<=15: continue
                        with self.lock:
                            if self.oracle is not None and t<=self.oracle[0]: continue
                            self.oracle=(t,p)
                        advanced[0]=time.monotonic(); status('Receiving fresh price updates'); self.notify()
                except (ValueError,TypeError,KeyError,AttributeError): return
            def error(ws,e): status('Connection error: '+type(e).__name__)
            ws=websocket.WebSocketApp(url,on_open=opened,on_message=message,on_error=error)
            def watchdog():
                last_ping=0.
                while not stop.wait(1):
                    elapsed=time.monotonic()-advanced[0]
                    if elapsed>20:
                        status('No advancing fresh prices for 20s; reconnecting'); ws.close(); return
                    if not modern and time.monotonic()-last_ping>=5:
                        try:
                            if ws.sock and ws.sock.connected: ws.send('PING'); last_ping=time.monotonic()
                        except Exception: ws.close(); return
            threading.Thread(target=watchdog,daemon=True).start()
            try: ws.run_forever(ping_interval=20,ping_timeout=10)
            except Exception as e: status('Connection error: '+type(e).__name__)
            finally:
                stop.set()
                with self.lock: self.oracle=None
                self.notify()
            time.sleep(3)

    def extras(self):
        now=time.time()
        with self.lock:
            trades=list(self.trades); started=self.connected_since
            ready=self.book_ready and 0<=now-self.book_time<=10
            bids=self.bids.copy() if ready else {}; asks=self.asks.copy() if ready else {}
        out={}
        if bids and asks:
            bid=max(bids); ask=min(asks); mid=(bid+ask)/2
            if 0<bid<ask:
                b=sum(q for p,q in bids.items() if p>=mid*.999); a=sum(q for p,q in asks.items() if p<=mid*1.001)
                if b+a>0: out.update(depth=(b-a)/(b+a),spread_bps=(ask-bid)/mid*10000)
        if started and trades and 0<=now-trades[-1][0]<=10:
            for n in (5,30,300):
                recent=[x for x in trades if 0<=now-x[0]<=n]
                if now-started>=n and trades[0][0]<=now-n and recent:
                    volume=sum(x[2] for x in recent)
                    if volume>0:
                        out[f'cvd_{n}']=sum(x[2]*x[3] for x in recent)
                        out[f'flow_{n}']=out[f'cvd_{n}']/volume
        if started and now-started>=330:
            out.update(liquidity_sweep(trades,now))
        out.update(pressure_intelligence(trades,now,started))
        return out
    def snapshot(self):
        now=time.time()
        with self.lock: trades=list(self.trades); oracle=self.oracle; started=self.connected_since
        last=trades[-1] if trades else None
        recent=[x for x in trades if 0<=now-x[0]<=60]
        flow=None
        if now-started>=60 and last and 0<=now-last[0]<=10 and len(recent)>=10:
            total=sum(x[2] for x in recent)
            if total>0: flow=sum(x[2]*x[3] for x in recent)/total
        return last,oracle,flow,len(recent)

@st.cache_resource
def live_v44(): return LiveV35()

def validate_candles(rows, now):
    df=pd.DataFrame(rows,columns=['time','low','high','open','close','volume'])
    df['time']=pd.to_datetime(pd.to_numeric(df.time),unit='s',utc=True)
    df['close']=pd.to_numeric(df.close,errors='coerce')
    df=df.sort_values('time').drop_duplicates('time').set_index('time')
    df=df[(df.index+pd.Timedelta(minutes=1)<=now) & np.isfinite(df.close) & (df.close>0)]
    expected=pd.date_range(end=now.floor('min')-pd.Timedelta(minutes=1),periods=150,freq='min')
    # Permit one delayed closing bar, never invent missing price history.
    for shift in (0,1):
        idx=expected-pd.Timedelta(minutes=shift)
        c=df.reindex(idx)
        if c.close.notna().tail(121).all():
            return c.loc[c.close.notna()].tail(121)
    raise ValueError(f'{len(df)} valid closed bars; missing {int(df.reindex(expected).close.isna().sum())}/150 recent minutes; need 121 consecutive bars')

def candles():
    now=pd.Timestamp.now(tz='UTC'); end=now.floor('min'); start=end-pd.Timedelta(minutes=180)
    errors=[]; rows=[]
    for attempt in range(2):
        try:
            a=requests.get(BASE+'/candles',params={'granularity':60,'start':start.isoformat(),'end':end.isoformat()},headers={'Cache-Control':'no-cache'},timeout=5); a.raise_for_status()
            batch=a.json()
            if not isinstance(batch,list): raise ValueError('Unexpected Coinbase response')
            rows.extend(batch)
            return validate_candles(rows,now),'Coinbase Exchange'
        except (requests.RequestException,ValueError,TypeError,KeyError) as e: errors.append(f'Coinbase attempt {attempt+1}: {e}')
    try:
        a=requests.get('https://api.kraken.com/0/public/OHLC',params={'pair':'XBTUSD','interval':1,'since':int(start.timestamp())},timeout=5); a.raise_for_status()
        data=a.json()
        if data.get('error'): raise ValueError(str(data['error']))
        result=data['result']; bars=next(v for k,v in result.items() if k!='last')
        rows=[[r[0],r[3],r[2],r[1],r[4],r[6]] for r in bars]
        return validate_candles(rows,now),'Kraken BTC/USD backup'
    except (requests.RequestException,ValueError,TypeError,KeyError,StopIteration,IndexError) as e: errors.append(f'Kraken: {e}')
    raise ValueError(' | '.join(errors))

class BackgroundV35:
    def __init__(self):
        self.lock=threading.Lock(); self.data={}; self.errors={}
        for key,fn,interval in [('candles',candles,20),('kraken',kraken_spot,3),('futures',futures,30)]:
            threading.Thread(target=self.run,args=(key,fn,interval),daemon=True).start()
    def run(self,key,fn,interval):
        while True:
            try:
                value=fn()
                with self.lock: self.data[key]=(time.time(),value); self.errors.pop(key,None)
            except Exception as e:
                with self.lock: self.errors[key]=str(e)[:250]
            time.sleep(interval)
    def get(self,key,max_age):
        with self.lock:
            item=self.data.get(key); error=self.errors.get(key,'warming up')
        return (item[1],None) if item and time.time()-item[0]<=max_age else (None,error)

def get_json(url,params=None):
    r=requests.get(url,params=params,timeout=4); r.raise_for_status(); return r.json()

def kraken_spot():
    d=get_json('https://api.kraken.com/0/public/Ticker',{'pair':'XBTUSD'})
    if d.get('error'): raise ValueError(d['error'])
    p=float(next(iter(d['result'].values()))['c'][0])
    if not math.isfinite(p) or p<=0: raise ValueError('Invalid ticker')
    return p

def futures():
    d=get_json('https://futures.kraken.com/derivatives/api/v3/tickers')
    x=next(x for x in d['tickers'] if x['symbol'].upper()=='PF_XBTUSD')
    return {k:float(x[k]) for k in ('openInterest','fundingRate','markPrice') if x.get(k) is not None and math.isfinite(float(x[k]))}

@st.cache_resource
def background_v35(): return BackgroundV35()

def chart_intelligence(df):
    """Closed OHLC bars only; confirmed pivots require two subsequent bars."""
    out={}; votes=[]; weights=[]
    raw=df[['open','high','low','close']].apply(pd.to_numeric,errors='coerce')
    for n,w in [(1,1),(5,2),(15,3),(30,2)]:
        bars=raw.resample(f'{n}min',label='left',closed='left').agg({'open':'first','high':'max','low':'min','close':'last'})
        counts=raw.close.resample(f'{n}min').count(); bars=bars[counts==n].tail(60)
        if len(bars)<8 or not np.isfinite(bars.to_numpy()).all() or not (bars.index.to_series().diff().dropna()==pd.Timedelta(minutes=n)).all(): continue
        o,h,l,c=bars.to_numpy().T
        if min(l)<=0 or np.any(h<np.maximum(o,c)) or np.any(l>np.minimum(o,c)): continue
        atr=float(np.mean((h-l)[-14:])); tol=max(atr*.1,c[-1]*.00005)
        highs=[i for i in range(2,len(c)-2) if h[i]>max(h[i-2:i]) and h[i]>max(h[i+1:i+3])]
        lows=[i for i in range(2,len(c)-2) if l[i]<min(l[i-2:i]) and l[i]<min(l[i+1:i+3])]
        structure=0; bos=0; choch=0
        if len(highs)>=2 and len(lows)>=2:
            dh=h[highs[-1]]-h[highs[-2]]; dl=l[lows[-1]]-l[lows[-2]]
            structure=1 if dh>tol and dl>tol else -1 if dh<-tol and dl<-tol else 0
        resistance=float(h[highs[-1]]) if highs else float(max(h[:-1]))
        support=float(l[lows[-1]]) if lows else float(min(l[:-1]))
        broken=1 if c[-1]>resistance+tol and c[-2]<=resistance+tol else -1 if c[-1]<support-tol and c[-2]>=support-tol else 0
        if broken and structure==broken: bos=broken
        if broken and structure==-broken: choch=broken
        body=abs(c[-1]-o[-1]); span=h[-1]-l[-1]; upper=h[-1]-max(o[-1],c[-1]); lower=min(o[-1],c[-1])-l[-1]
        pattern=0; candle=0
        if c[-2]<o[-2] and c[-1]>o[-1] and o[-1]<=c[-2] and c[-1]>=o[-2]: pattern=1; candle=1
        elif c[-2]>o[-2] and c[-1]<o[-1] and o[-1]>=c[-2] and c[-1]<=o[-2]: pattern=-1; candle=-1
        elif span>0 and body<=span*.1: pattern=3
        elif body>0 and lower>=2*body and upper<=body and c[-2]<c[-4]: pattern=2; candle=1
        elif body>0 and upper>=2*body and lower<=body and c[-2]>c[-4]: pattern=-2; candle=-1
        prefix=f'chart_{n}m_'; score=float(np.clip(.55*structure+.30*(bos or choch)+.15*candle,-1,1))
        out.update({prefix+'structure':structure,prefix+'bos':bos,prefix+'choch':choch,prefix+'support':support,prefix+'resistance':resistance,prefix+'pattern':pattern,prefix+'score':score})
        votes.append(score); weights.append(w)
    if votes: out['chart_signal']=float(np.average(votes,weights=weights))
    return out

def enhanced(c,df,price,target,minutes,flow,extra):
    probs,eff,sigma,score,e9,e21=predict(c,price,target,minutes,flow)
    old=probs.pop('Hybrid'); probs['V2 baseline']=old
    signals=[]
    for key,name,scale,horizon in [('depth','Liquidity',.15,1),('flow_300','Five-minute flow',.15,3)]:
        if key in extra:
            p=probability(price,target,minutes,sigma,scale*sigma*extra[key]*min(horizon,minutes)/minutes)
            probs[name]=p; signals.append(p)
    # VWAP is a contextual trend feature, not a guarantee of mean reversion.
    tail=df.tail(60); vol=pd.to_numeric(tail.volume,errors='coerce'); typical=(pd.to_numeric(tail.high,errors='coerce')+pd.to_numeric(tail.low,errors='coerce')+tail.close)/3
    if vol.notna().all() and (vol>=0).all() and vol.sum()>0 and typical.notna().all():
        vwap=float((typical*vol).sum()/vol.sum()); extra['vwap_60']=vwap
        signal=float(np.clip(math.log(c.iloc[-1]/vwap)/(sigma*math.sqrt(60)),-1,1))
        p=probability(price,target,minutes,sigma,.10*sigma*signal*min(10,minutes)/minutes)
        probs['VWAP trend']=p; signals.append(p)
    probs['Hybrid']=.8*old+.2*float(np.mean(signals)) if signals else old
    probs['V3.2 baseline']=probs['Hybrid']
    if extra.get('sweep_confirmed') and extra.get('sweep_signal'):
        signal=extra['sweep_signal']
        p=probability(price,target,minutes,sigma,.15*sigma*signal*min(2,minutes)/minutes)
        probs['Liquidity sweep']=p
        probs['Hybrid']=.95*probs['Hybrid']+.05*p
    probs['V3.3 baseline']=probs['Hybrid']
    if 'pressure_signal' in extra:
        signal=extra['pressure_signal']
        p=probability(price,target,minutes,sigma,.20*sigma*signal*min(2,minutes)/minutes)
        probs['Pressure intelligence']=p
        if abs(signal)>=.15:
            probs['Hybrid']=.95*probs['Hybrid']+.05*p
    probs['V3.4 baseline']=probs['Hybrid']
    if 'chart_signal' in extra:
        signal=extra['chart_signal']
        p=probability(price,target,minutes,sigma,.20*sigma*signal*min(5,minutes)/minutes)
        probs['Price action']=p
        if abs(signal)>=.15: probs['Hybrid']=.95*probs['Hybrid']+.05*p
    return probs,eff,sigma,score,e9,e21

def probability(price,target,minutes,sigma,drift=0):
    if min(price,target,minutes,sigma)<=0: raise ValueError('Invalid model inputs')
    return .5*(1+math.erf((math.log(price/target)+drift*minutes)/(sigma*math.sqrt(2*minutes))))

def predict(c,price,target,minutes,flow):
    moves,e9,e21,score,_,_,_=models(c,price,target,minutes)
    r=np.log(c).diff().dropna(); sigma=max(float(r.tail(120).std()),float(r.ewm(span=30).std().iloc[-1]),1e-6)
    efficiency=abs(float(r.tail(30).sum()))/max(float(r.tail(30).abs().sum()),1e-12)
    trending=efficiency>=.30
    drift=float(np.clip(.25*(.5*moves[1]/5+.3*moves[2]/15+.2*moves[3]/30),-sigma*.5,sigma*.5))
    trend=float(np.clip(.2*math.log(e9.iloc[-1]/e21.iloc[-1])/12,-sigma*.5,sigma*.5))
    probs={'Statistical':probability(price,target,minutes,sigma),'Momentum':probability(price,target,minutes,sigma,drift),'Trend':probability(price,target,minutes,sigma,trend)}
    weights={'Statistical':.35 if trending else .65,'Momentum':.30 if trending else .15,'Trend':.25 if trending else .10}
    if flow is not None:
        # Flow influence decays: assume only the next 2 minutes are affected.
        probs['Order flow']=probability(price,target,minutes,sigma,.20*sigma*flow*min(2,minutes)/minutes); weights['Order flow']=.10
    probs['Hybrid']=sum(probs[k]*v for k,v in weights.items())/sum(weights.values())
    return probs,efficiency,sigma,score,e9,e21

class EventEngine:
    """Session-owned worker. Feed events wake it; a timer also checks expiry.
    No Streamlit calls or database writes from this thread.
    """
    def __init__(self,feed,bg,source,target,end):
        self.feed,self.bg,self.source,self.target,self.end=feed,bg,source,target,end
        self.lock=threading.Lock(); self.active=time.monotonic(); self.closed=False
        self.chart_key=None; self.chart_features={}; self.result=None; self.error='Prediction engine warming up'; self.count=0
        self.thread=threading.Thread(target=self.run,daemon=True); self.thread.start()
    def touch(self):
        with self.lock:
            self.active=time.monotonic()
            return self.result,self.error,self.count
    def stop(self):
        with self.lock: self.closed=True
        self.feed.notify()
    def run(self):
        revision=-1; previous=0.
        while True:
            with self.lock:
                if self.closed or time.monotonic()-self.active>45: return
            with self.feed.changed:
                self.feed.changed.wait_for(lambda: self.feed.revision!=revision,timeout=1.)
                revision=self.feed.revision
            delay=.25-(time.monotonic()-previous)
            if delay>0: time.sleep(delay)
            previous=time.monotonic()
            try:
                result=self.calculate(); error=None
            except Exception as exc:
                result=None; error=str(exc)[:300]
            with self.lock:
                if self.closed: return
                self.result=result; self.error=error; self.count+=int(result is not None)
    def calculate(self):
        started=time.perf_counter()
        now=pd.Timestamp.now(tz='UTC'); seconds=(self.end-now).total_seconds()
        if seconds<=0: raise ValueError('Market expired')
        if not self.target: raise ValueError('Enter the exact target to start predictions.')
        last,oracle,flow,count=self.feed.snapshot(); tick=oracle if self.source.startswith('Chainlink') else last
        if tick is None or not 0<=now.timestamp()-tick[0]<=15: raise ValueError('Selected feed warming up or stale')
        data,error=self.bg.get('candles',90)
        if data is None: raise ValueError(f'Candle data unavailable: {error}')
        df,candle_source=data; c=df.close.astype(float)
        if now.timestamp()-df.index[-1].timestamp()>150: raise ValueError('Historical candles became stale')
        price=tick[1]; extra=self.feed.extras()
        chart_key=(id(df),df.index[-1],candle_source)
        if chart_key!=self.chart_key:
            self.chart_features=chart_intelligence(df); self.chart_key=chart_key
        extra.update(self.chart_features)
        spot,spot_error=self.bg.get('kraken',12); fut,fut_error=self.bg.get('futures',90)
        if spot is not None and last and 0<=now.timestamp()-last[0]<=10: extra['kraken_coinbase_basis_bps']=(spot/last[1]-1)*10000
        if fut: extra.update({'futures_'+k:v for k,v in fut.items()})
        probs,eff,sigma,score,e9,e21=enhanced(c,df,price,self.target,seconds/60,flow,extra)
        return dict(now=now,seconds=seconds,tick=tick,price=price,flow=flow,count=count,c=c,candle_source=candle_source,extra=extra,spot=spot,spot_error=spot_error,fut=fut,fut_error=fut_error,probs=probs,eff=eff,sigma=sigma,score=score,e9=e9,e21=e21,ms=(time.perf_counter()-started)*1000,completed=time.time())

DB=os.environ.get('BTC_PAPER_DB','btc_paper_v35.sqlite')
def db():
    con=sqlite3.connect(DB,timeout=10)
    con.execute('CREATE TABLE IF NOT EXISTS forecasts (hour TEXT, bucket INTEGER, model TEXT, p REAL, target REAL, source TEXT, recorded TEXT, outcome INTEGER, PRIMARY KEY(hour,bucket,model,source))')
    con.execute("CREATE TABLE IF NOT EXISTS features (hour TEXT,bucket INTEGER,source TEXT,recorded TEXT,data TEXT,PRIMARY KEY(hour,bucket,source))")
    return con

def record(hour,bucket,probs,target,source,now,extra=None):
    with db() as con:
        con.execute('INSERT OR IGNORE INTO features VALUES (?,?,?,?,?)',(hour,bucket,source,now,json.dumps(extra or {},allow_nan=False)))
        con.executemany('INSERT OR IGNORE INTO forecasts VALUES (?,?,?,?,?,?,?,NULL)',[(hour,bucket,k,v,target,source,now) for k,v in probs.items()])

def history():
    with db() as con: return pd.read_sql_query('SELECT * FROM forecasts ORDER BY hour DESC,bucket,model',con)

# V3.6: independent public-market radar; no order execution.
from concurrent.futures import ThreadPoolExecutor

def radar_slugs(start, n):
    if n != 60: return [f'btc-updown-{n}m-{int(start.timestamp())}']
    et=start.tz_convert('America/New_York'); prefix=f'bitcoin-up-or-down-{et.strftime("%B").lower()}-{et.day}'
    hour=f'{et.hour%12 or 12}{"am" if et.hour<12 else "pm"}-et'
    return [f'{prefix}-{et.year}-{hour}',f'{prefix}-{hour}',f'btc-updown-1h-{int(start.timestamp())}']

def discover_market(start,n):
    end=start+pd.Timedelta(minutes=n)
    for slug in radar_slugs(start,n):
        rows=get_json('https://gamma-api.polymarket.com/events',{'slug':slug})
        for event in rows:
            for m in event.get('markets',[]):
                if m.get('closed') or not m.get('acceptingOrders') or not m.get('enableOrderBook'): continue
                if abs((pd.Timestamp(m['endDate'])-end).total_seconds())>2: continue
                labels=m['outcomes']; ids=m['clobTokenIds']
                if isinstance(labels,str): labels=json.loads(labels)
                if isinstance(ids,str): ids=json.loads(ids)
                tokens=dict(zip([s.lower() for s in labels],ids))
                if set(tokens)=={'up','down'} and len(set(tokens.values()))==2:
                    return dict(slug=slug,tokens=tokens,end=end.timestamp())
    raise ValueError('No matching active market found')

def read_book(token):
    d=get_json('https://clob.polymarket.com/book',{'token_id':token})
    if str(d.get('asset_id'))!=str(token): raise ValueError('Wrong book token')
    ts=float(d['timestamp'])/1000
    if not 0<=time.time()-ts<=15: raise ValueError('Stale book timestamp')
    bids=[(float(x['price']),float(x['size'])) for x in d['bids'] if float(x['size'])>0]
    asks=[(float(x['price']),float(x['size'])) for x in d['asks'] if float(x['size'])>0]
    if not bids or not asks: raise ValueError('One-sided book')
    bid,bs=max(bids); ask,az=min(asks)
    if not 0<bid<=ask<1 or not all(math.isfinite(x) for x in (bs,az)): raise ValueError('Invalid book')
    return dict(bid=bid,ask=ask,bs=bs,az=az,ts=ts)

TREND_WINDOWS={5:(5,30,135,300,10),15:(30,180,600,900,30),60:(60,300,1800,3600,60)}

class SustainedTrend:
    """Independent persistent underlying-price bias. Scores are not probabilities."""
    def __init__(self):
        self.side='NEUTRAL'; self.since=None; self.pending=None; self.pending_since=None
        self.last=None; self.flips=0; self.changes=0; self.last_direction=None
    def update(self, now, moves, structure):
        fast,short,primary,broad=moves
        # Deadband in bps; longer horizons dominate, fast move is diagnostic only.
        def vote(v, threshold): return 1 if v>=threshold else -1 if v<=-threshold else 0
        score=.20*vote(short,2)+.45*vote(primary,3)+.25*vote(broad,4)+.10*structure
        desired='UP' if score>=.55 else 'DOWN' if score<=-.55 else 'NEUTRAL'
        confirm=self.confirm
        if self.last is None or now-self.last>4:
            self.pending=None; self.pending_since=None
            if self.last is not None:
                self.side='NEUTRAL'; self.since=now
        self.last=now
        if desired==self.side:
            self.pending=None; self.pending_since=None
        else:
            if desired!=self.pending:
                self.pending=desired; self.pending_since=now
            # Neutral needs sustained loss of agreement, not one noisy tick.
            wait=confirm if desired!='NEUTRAL' else confirm*2
            if now-self.pending_since>=wait:
                self.side=desired; self.since=now; self.changes+=1
                if desired!='NEUTRAL':
                    if self.last_direction and self.last_direction!=desired: self.flips+=1
                    self.last_direction=desired
                self.pending=None; self.pending_since=None
        sign=1 if self.side=='UP' else -1 if self.side=='DOWN' else 0
        if self.side=='NEUTRAL': label='Uncertain / awaiting confirmation'
        elif self.pending and self.pending!=self.side: label='Potential reversal / weakening' if self.pending!='NEUTRAL' else 'Trend weakening'
        elif sign*fast< -1: label='Countertrend pullback (not confirmed reversal)'
        else: label='Trend maintained'
        return dict(side=self.side,fast=fast,short=short,primary=primary,broad=broad,score=score,structure=structure,label=label,duration=now-self.since if self.since is not None else 0,flips=self.flips,changes=self.changes,pending=self.pending,progress=0 if self.pending_since is None else now-self.pending_since,confirm=confirm)


class AdaptiveFive(SustainedTrend):
    """Experimental 5m bias: decay, neutral invalidation, adaptive confirmation."""
    def __init__(self):
        super().__init__(); self.fresh=None; self.confirm=10
    def update(self, now, moves, structure, extra=None):
        extra=extra or {}; fast,short,primary,broad=moves
        def vote(v,t): return 1 if v>=t else -1 if v<=-t else 0
        pressure=extra.get('pressure_signal'); pv=vote(pressure,.25) if pressure is not None else 0
        score=.10*vote(fast,1)+.25*vote(short,2)+.30*vote(primary,3)+.15*vote(broad,4)+.10*structure+.10*pv
        desired='UP' if score>=.45 else 'DOWN' if score<=-.45 else 'NEUTRAL'
        if self.last is None or now-self.last>4:
            self.side='NEUTRAL'; self.since=now; self.pending=None; self.pending_since=None; self.fresh=None
        self.last=now
        sign=1 if self.side=='UP' else -1 if self.side=='DOWN' else 0
        opposing=[]
        if sign:
            if sign*short<=-3 and sign*fast<=-1: opposing.append('Momentum reversal')
            if sign*pv<0: opposing.append('Opposing pressure')
            if sign*structure<0: opposing.append('Opposing candle structure')
            if extra.get('sweep_confirmed') and sign*extra.get('sweep_signal',0)<0: opposing.append('Opposing confirmed sweep')
            if extra.get('pressure_divergence') and sign*extra.get('pressure_move_30',0)<0: opposing.append('Price/pressure divergence')
            if abs(fast)>=5 and sign*fast<0: opposing.append('Rapid adverse price move')
        if sign and sign*score>=.45 and sign*short>=2 and not opposing: self.fresh=now
        age=now-self.fresh if self.fresh is not None else 0
        effective=score*(max(.35,1-age/120) if sign and sign*score>0 else 1)
        # Require separate price and flow/structure evidence for emergency invalidation.
        price_adverse=sign and sign*short<=-3 and sign*fast<=-1
        independent=sign and (sign*pv<0 or sign*structure<0 or (extra.get('sweep_confirmed') and sign*extra.get('sweep_signal',0)<0))
        emergency=bool(price_adverse and independent)
        health='Unconfirmed' if not sign else 'Healthy'
        if sign and (sign*effective<.30 or opposing): health='Weakening'
        if sign and (sign*effective<=0 or age>=60 or (extra.get('pressure_exhaustion') and sign*short<0)): health='Exhausted'
        if emergency: health='Invalidated'
        def change(side):
            if side==self.side: return
            self.side=side; self.since=now; self.changes+=1; self.pending=None; self.pending_since=None
            self.fresh=now if side!='NEUTRAL' else None
            if side!='NEUTRAL':
                if self.last_direction and self.last_direction!=side: self.flips+=1
                self.last_direction=side
        wait=3 if abs(score)>=.70 and pv*score>0 else 6 if abs(score)>=.55 else 10
        if sign and health in ('Invalidated','Exhausted'):
            change('NEUTRAL') # never reverse immediately on invalidation
        else:
            if sign and health=='Weakening' and desired==self.side: desired='NEUTRAL'
            if sign and desired not in (self.side,'NEUTRAL'): desired='NEUTRAL'
            if desired==self.side: self.pending=None; self.pending_since=None
            else:
                if desired!=self.pending: self.pending=desired; self.pending_since=now
                if desired=='NEUTRAL': wait=3 if health=='Weakening' else 6
                if now-self.pending_since>=wait: change(desired)
        if self.side=='NEUTRAL' and health=='Healthy': health='Unconfirmed'
        if self.pending and health=='Healthy': health='Weakening'
        return dict(side=self.side,fast=fast,short=short,primary=primary,broad=broad,score=effective,raw_score=score,structure=structure,label=health+' / '+(', '.join(opposing) or 'monitoring fresh evidence'),health=health,freshness=age,pressure=pressure,duration=now-self.since if self.since is not None else 0,flips=self.flips,changes=self.changes,pending=self.pending,progress=0 if self.pending_since is None else now-self.pending_since,confirm=wait,wait=wait)


def sustained_features(hist, candles_data,n,now, partial=False):
    fast,short,primary,broad,_=TREND_WINDOWS[n]
    if not hist or not 0<=now-hist[-1][0]<=4: return None
    t,p=hist[-1]
    # Use only uninterrupted recent live samples; historical Coinbase closes seed
    # longer windows on startup. No cross-exchange price splice.
    i=len(hist)-1
    while i>0 and 0<hist[i][0]-hist[i-1][0]<=4: i-=1
    live=hist[i:]; historical=[]
    if candles_data is not None and candles_data[1]=='Coinbase Exchange':
        df=candles_data[0]
        historical=[(idx.timestamp()+60,float(row.close)) for idx,row in df.iterrows() if idx.timestamp()+60<=t]
        if not historical or t-historical[-1][0]>150: historical=[]
        elif live[0][0]-historical[-1][0]>150: historical=[]
    def prior(w):
        target=t-w
        for ts,price in reversed(live):
            if ts<=target: return price if target-ts<=4 else None
        if w<60: return None
        for ts,price in reversed(historical):
            if ts<=target: return price if target-ts<=65 else None
        return None
    refs=[prior(w) for w in (fast,short,primary,broad)]
    if not partial and any(x is None or x<=0 for x in refs): return None
    moves=[10000*(p/x-1) if x is not None and x>0 else None for x in refs]
    if partial and (sum(x is not None for x in moves)<2 or not any(x is not None for x in moves[1:])): return None
    # Completed candle swing proxy: compare nonoverlapping blocks of highs/lows.
    structure=0
    if historical:
        df=candles_data[0]; k={5:1,15:3,60:10}[n]
        if len(df)>=2*k:
            a,b=df.iloc[-2*k:-k],df.iloc[-k:]
            if b.high.max()>a.high.max() and b.low.min()>a.low.min(): structure=1
            elif b.high.max()<a.high.max() and b.low.min()<a.low.min(): structure=-1
    return moves,structure

def opening_target(start,n):
    end=start+pd.Timedelta(minutes=n)
    if n==60:
        rows=get_json('https://api.binance.com/api/v3/klines',dict(symbol='BTCUSDT',interval='1h',startTime=int(start.timestamp()*1000),limit=1))
        if not rows or int(rows[0][0])!=int(start.timestamp()*1000): raise ValueError('Wrong hourly candle')
        value=float(rows[0][1]); source='Binance BTC/USDT candle open (verify market rules)'
    else:
        slug=radar_slugs(start,n)[0]
        rows=get_json('https://gamma-api.polymarket.com/events',{'slug':slug})
        event=next((e for e in rows if e.get('slug')==slug and any(abs((pd.Timestamp(m['endDate'])-end).total_seconds())<=2 for m in e.get('markets',[]) if m.get('endDate'))),None)
        if event is None: raise ValueError('Matching market unavailable')
        raw=(event.get('eventMetadata') or {}).get('priceToBeat')
        source='Polymarket event metadata'
        if raw is None:
            data=get_json('https://polymarket.com/api/crypto/crypto-price',dict(symbol='BTC',eventStartTime=start.strftime('%Y-%m-%dT%H:%M:%SZ'),endDate=end.strftime('%Y-%m-%dT%H:%M:%SZ'),variant={5:'fiveminute',15:'fifteenminute'}[n]))
            raw=data.get('openPrice'); source='Polymarket website opening price (experimental endpoint)'
        value=float(raw)
    if not math.isfinite(value) or value<=0: raise ValueError('Invalid opening price')
    return value,source

class OpeningFeed:
    def __init__(self):
        self.lock=threading.Lock(); self.values={}; self.errors={}; self.hour_tick=None
        for n in (5,15,60):
            threading.Thread(target=self.run,args=(n,),daemon=True).start()
    def run(self,n):
        while True:
            start=pd.Timestamp.now(tz='UTC').floor(f'{n}min'); key=(n,int(start.timestamp()))
            with self.lock: exists=key in self.values
            if not exists:
                try:
                    value=opening_target(start,n)
                    with self.lock:
                        self.values[key]=value; self.errors.pop(n,None)
                        self.values={k:v for k,v in self.values.items() if k[1]>=time.time()-7200}
                except Exception as e:
                    with self.lock: self.errors[n]=str(e)[:140]
            if n==60:
                try:
                    rows=get_json('https://api.binance.com/api/v3/klines',dict(symbol='BTCUSDT',interval='1h',startTime=int(start.timestamp()*1000),limit=1))
                    if rows and int(rows[0][0])==int(start.timestamp()*1000):
                        price=float(rows[0][4]); stamp=time.time()
                        if math.isfinite(price) and price>0:
                            with self.lock: self.hour_tick=(key,stamp,price)
                except Exception: pass
            time.sleep(3 if n==60 or not exists else 2)
    def get(self,n,start):
        with self.lock: return self.values.get((n,int(start.timestamp()))),self.errors.get(n,'Awaiting publication')
    def hourly(self,start):
        with self.lock: tick=self.hour_tick
        return tick[1:] if tick and tick[0]==(60,int(start.timestamp())) else None

@st.cache_resource
def opening_feed_v57(): return OpeningFeed()

def opening_forecast(price,sigma,seconds):
    if not all(math.isfinite(x) for x in (price,sigma,seconds)) or min(price,sigma,seconds)<=0: return None
    width=price*max(sigma,.0001)*math.sqrt(seconds/60)
    return price,max(0,price-width),price+width

class StreamingBooks:
    """Public market channel; isolated per contract pair, REST fallback outside class."""
    def __init__(self,tokens):
        self.tokens=set(map(str,tokens)); self.lock=threading.Lock(); self.books={}; self.flow={}; self.stop=threading.Event(); self.ws=None
        self.last_error=""; self.connected=False; self.messages=0; self.last_message=0.; self.reconnects=0
        self.thread=threading.Thread(target=self.run,daemon=True); self.thread.start()
    def close(self):
        self.stop.set()
        if self.ws: self.ws.close()
    def message(self,ws,raw):
        if raw in ('PING','PONG'): return
        with self.lock: self.messages+=1; self.last_message=time.time()
        try: events=json.loads(raw)
        except (ValueError,TypeError): return
        for e in (events if isinstance(events,list) else [events]):
            try:
                kind=e.get('event_type'); t=float(e['timestamp'])/1000; now=time.time()
                if not -1<=now-t<=15: continue
                with self.lock:
                    if kind=='book':
                        token=str(e['asset_id'])
                        if token not in self.tokens: continue
                        old=self.books.get(token)
                        if old and t<old[2]: continue
                        self.books[token]=({float(x['price']):float(x['size']) for x in e['bids'] if float(x['size'])>0},{float(x['price']):float(x['size']) for x in e['asks'] if float(x['size'])>0},t)
                    elif kind=='price_change':
                        for c in e.get('price_changes',[]):
                            token=str(c['asset_id']); old=self.books.get(token)
                            if not old or t<old[2]: continue
                            bids,asks,_=old; side=c['side']; levels=bids if side=='BUY' else asks if side=='SELL' else None
                            if levels is None: continue
                            price,size=float(c['price']),float(c['size'])
                            if not (math.isfinite(price) and math.isfinite(size) and 0<price<1 and size>=0): continue
                            if size>0: levels[price]=size
                            else: levels.pop(price,None)
                            self.books[token]=(bids,asks,t)
                    elif kind=='last_trade_price':
                        token=str(e['asset_id']); side=e['side']; size=float(e['size'])
                        if token in self.tokens and side in ('BUY','SELL') and math.isfinite(size) and size>0:
                            self.flow.setdefault(token,deque(maxlen=2000)).append((t,size if side=='BUY' else -size))
            except (KeyError,ValueError,TypeError,AttributeError): continue
    def run(self):
        while not self.stop.is_set():
            with self.lock: self.books.clear(); self.flow.clear()
            def opened(ws):
                with self.lock: self.connected=True; self.last_error=''
                ws.send(json.dumps({'assets_ids':sorted(self.tokens),'type':'market','initial_dump':True}))
                def heartbeat():
                    while not self.stop.wait(9):
                        if not ws.sock or not ws.sock.connected: break
                        try: ws.send('PING')
                        except Exception: break
                threading.Thread(target=heartbeat,daemon=True).start()
            def error(ws, exc):
                with self.lock: self.last_error=str(exc)[:180]
            self.ws=websocket.WebSocketApp('wss://ws-subscriptions-clob.polymarket.com/ws/market',on_open=opened,on_message=self.message,on_error=error)
            try:
                if not self.stop.is_set(): self.ws.run_forever(ping_interval=20,ping_timeout=10)
            except Exception as exc: error(self.ws,exc)
            with self.lock: self.connected=False; self.reconnects+=1; self.books.clear(); self.flow.clear()
            self.stop.wait(1)
    def diagnostics(self):
        with self.lock:
            now=time.time()
            return dict(connected=self.connected,messages=self.messages,reconnects=self.reconnects,error=self.last_error,age=round(now-self.last_message,1) if self.last_message else None,books=len(self.books),book_ages=[round(now-v[2],1) for v in self.books.values()])
    def get(self,tokens):
        now=time.time(); out={}
        with self.lock:
            for side,token in tokens.items():
                item=self.books.get(str(token))
                if not item: return None
                bids,asks,t=item
                if not bids or not asks or not 0<=now-t<=3: return None
                bid,ask=max(bids),min(asks)
                if not 0<bid<=ask<1: return None
                bd=sum(bids[x] for x in sorted(bids,reverse=True)[:5]); ad=sum(asks[x] for x in sorted(asks)[:5])
                trades=[v for stamp,v in self.flow.get(str(token),()) if 0<=now-stamp<=5]
                flow=sum(trades)/max(1,sum(abs(v) for v in trades)) if trades else 0.
                out[side]=dict(bid=bid,ask=ask,bs=bids[bid],az=asks[ask],ts=t,depth=(bd-ad)/max(1e-9,bd+ad),flow=flow,trade_n=len(trades),source='WebSocket')
        return out

class RadarFeed:
    def __init__(self,feed):
        self.feed=feed; self.lock=threading.Lock(); self.rows={}; self.errors={}; self.btc_history=deque(maxlen=3900); self.offsets57={5:deque(maxlen=120),15:deque(maxlen=120),60:deque(maxlen=120)}; self.trend_results={}; self.trend_episodes59={n:deque(maxlen=300) for n in TREND_WINDOWS}; self.trend_previous59={}; self.upcoming={}; self.upcoming_errors={}; self.trend_states={n:(AdaptiveFive() if n==5 else SustainedTrend()) for n in TREND_WINDOWS}; self.bg=background_v35()
        self.stream_diagnostics={}
        self.btc_error=""; self.btc_error_count=0
        for n,state in self.trend_states.items(): state.confirm=TREND_WINDOWS[n][-1]
        threading.Thread(target=self.sample_btc,daemon=True).start()
        for n in (5,15,60):
            threading.Thread(target=self.run,args=(n,),daemon=True).start()
            threading.Thread(target=self.run_upcoming,args=(n,),daemon=True).start()
    def sample_btc(self):
        while True:
            try:
                now=time.time()
                with self.feed.lock:
                    last=self.feed.trades[-1] if self.feed.trades else None
                    trades=list(self.feed.trades); started=self.feed.connected_since
                if last and 0<=now-last[0]<=4 and math.isfinite(last[1]) and last[1]>0:
                    with self.lock:
                        self.btc_history.append((now,last[1])); hist=list(self.btc_history)
                    with self.feed.lock: oracle=self.feed.oracle
                    if oracle and 0<=now-oracle[0]<=3 and abs(last[0]-oracle[0])<=1:
                        with self.lock:
                            for k in (5,15): self.offsets57[k].append((now,oracle[1]-last[1]))
                    hourly=opening_feed_v57().hourly(pd.Timestamp.fromtimestamp(now,tz="UTC").floor("60min"))
                    if hourly and 0<=now-hourly[0]<=3 and abs(last[0]-hourly[0])<=1:
                        with self.lock: self.offsets57[60].append((now,hourly[1]-last[1]))
                    candles_data,_=self.bg.get('candles',90)
                    results={}
                    for n,state in self.trend_states.items():
                        features=sustained_features(hist,candles_data,n,now)
                        if features is not None:
                            if n==5:
                                extra=pressure_intelligence(trades,now,started); extra.update(liquidity_sweep(trades,now))
                                results[n]=(now,state.update(now,*features,extra))
                            else: results[n]=(now,state.update(now,*features))
                    with self.lock:
                        if not hasattr(self,"trend_episodes59"): self.trend_episodes59={}
                        if not hasattr(self,"trend_previous59"): self.trend_previous59={}
                        for k,(stamp,b) in results.items():
                            self.trend_episodes59.setdefault(k,deque(maxlen=300))
                            prev=self.trend_previous59.get(k)
                            if prev and 0<stamp-prev[0]<=4 and prev[1]['side'] in ('UP','DOWN') and prev[1]['side']!=b['side']:
                                duration=float(prev[1].get('duration',0))
                                if duration>=TREND_WINDOWS[k][0]: self.trend_episodes59[k].append((prev[1]['side'],duration))
                            self.trend_previous59[k]=(stamp,dict(b))
                        self.trend_results=results
                        self.btc_error=""
            except Exception as exc:
                with self.lock:
                    self.btc_error=str(exc)[:180]; self.btc_error_count+=1
                SCALPER_LOG.warning("BTC trend sampling failed: %s", exc)
            time.sleep(1)
    def next_bias(self,n,now):
        with self.lock: result=self.trend_results.get(n)
        return result[1] if result and 0<=now-result[0]<=4 else None
    def partial_bias(self,n,now,data):
        with self.lock: hist=list(self.btc_history)
        features=sustained_features(hist,data,n,now,partial=True)
        if features is None: return None
        moves,structure=features
        return dict(zip(("fast","short","primary","broad"),moves),structure=structure,side="NEUTRAL",health="Partial history",partial=True,pending=None)
    def run(self,n):
        market=None; hist=deque(maxlen=16000); retry=0; stream=None; fallback=None; rest_at=0
        with ThreadPoolExecutor(max_workers=2) as pool:
            while True:
                try:
                    now=pd.Timestamp.now(tz='UTC'); start=now.floor(f'{n}min'); end=(start+pd.Timedelta(minutes=n)).timestamp()
                    if market is None or market['end']!=end:
                        market=None; hist.clear()
                        if stream: stream.close(); stream=None
                        fallback=None; rest_at=0
                        with self.lock: self.rows.pop(n,None)
                        market=discover_market(start,n)
                        stream=StreamingBooks(market['tokens'].values())
                        with self.lock: self.stream_diagnostics[(n,'current')]=stream
                    books=stream.get(market['tokens']) if stream else None
                    if books is None:
                        if fallback is None or time.time()-rest_at>=2:
                            fallback=dict(zip(('up','down'),pool.map(read_book,[market['tokens']['up'],market['tokens']['down']])))
                            rest_at=time.time()
                        books=fallback
                    if any(not 0<=time.time()-b['ts']<=3 for b in books.values()): raise ValueError('Stale market feed')
                    last,oracle,_,_=self.feed.snapshot(); t=time.time()
                    if t>=end: raise ValueError('Market rolled over')
                    btc=last[1] if last and 0<=t-last[0]<=10 else None
                    stamp=max(b['ts'] for b in books.values())
                    if not hist or stamp>hist[-1][0]:
                        hist.append((stamp,btc,*[(books[s]['bid']+books[s]['ask'])/2 for s in ('up','down')]))
                    with self.lock: self.rows[n]=(market,books,list(hist)); self.errors.pop(n,None)
                    retry=0
                except Exception as e:
                    with self.lock: self.rows.pop(n,None); self.errors[n]=str(e)[:180]
                    retry=min(retry+1,5)
                time.sleep(.25 if not retry else min(2,.25*2**retry))
    def run_upcoming(self,n):
        market=None; hist=deque(maxlen=4000); stream=None; fallback=None; rest_at=0
        with ThreadPoolExecutor(max_workers=2) as pool:
            while True:
                try:
                    start=pd.Timestamp.now(tz='UTC').floor(f'{n}min')+pd.Timedelta(minutes=n)
                    end=(start+pd.Timedelta(minutes=n)).timestamp()
                    if market is None or market['end']!=end:
                        market=None; hist.clear()
                        if stream: stream.close(); stream=None
                        fallback=None; rest_at=0
                        with self.lock: self.upcoming.pop(n,None)
                        market=discover_market(start,n)
                        stream=StreamingBooks(market['tokens'].values())
                        with self.lock: self.stream_diagnostics[(n,'next')]=stream
                    books=stream.get(market['tokens']) if stream else None
                    if books is None:
                        if fallback is None or time.time()-rest_at>=2:
                            fallback=dict(zip(('up','down'),pool.map(read_book,[market['tokens']['up'],market['tokens']['down']])))
                            rest_at=time.time()
                        books=fallback
                    if any(not 0<=time.time()-b['ts']<=3 for b in books.values()): raise ValueError('Stale market feed')
                    t=time.time()
                    if t>=start.timestamp(): raise ValueError('Upcoming round has opened')
                    stamp=max(b['ts'] for b in books.values())
                    if not hist or stamp>hist[-1][0]:
                        hist.append((stamp,None,*[(books[k]['bid']+books[k]['ask'])/2 for k in ('up','down')]))
                    with self.lock:
                        self.upcoming[n]=(market,books,list(hist)); self.upcoming_errors.pop(n,None)
                except Exception as e:
                    with self.lock:
                        self.upcoming.pop(n,None); self.upcoming_errors[n]=str(e)[:180]
                time.sleep(.25 if n in self.upcoming else 3)
    def get_upcoming(self):
        with self.lock: return self.upcoming.copy(),self.upcoming_errors.copy()
    def get(self):
        with self.lock: return self.rows.copy(),self.errors.copy()

@st.cache_resource
def radar_feed_v613(): return RadarFeed(live_v44())

def trend_stage(hist,n,bias):
    if not bias or bias['side']=='NEUTRAL' or not hist: return None
    side=bias['side'].lower(); j=2 if side=='up' else 3
    t=hist[-1][0]; window=TREND_WINDOWS[n][0]
    a=next((x for x in reversed(hist) if window<=t-x[0]<=window+6),None)
    if not a: return None
    change=hist[-1][j]-a[j]; sign=1 if side=='up' else -1
    if bias['pending'] or sign*bias['fast']< -1: stage='Pullback / weakening — no confirmation'
    elif change>=.02 and sign*bias['fast']>1: stage='Contract momentum aligned'
    else: stage='Trend maintained / contract unconfirmed'
    return side,stage,bias['fast'],bias['primary'],change

def settlement_read(price, target, remaining, age, sigma, bias, max_age=3):
    """Current-round experimental estimate; no extrapolation of an unknown next target."""
    if not all(math.isfinite(x) for x in (price,target,remaining,age,sigma)) or min(price,target,remaining,sigma)<=0 or not 0<=age<=max_age:
        return None
    # Zero-drift baseline; conservative time floor covers feed age and sampling uncertainty.
    effective=max(remaining, 5)+age
    scale=max(sigma,.0001)*math.sqrt(effective/60)
    z=math.log(price/target)/scale
    prob=.5*(1+math.erf(z/math.sqrt(2)))
    # Never report certainty; this is a heuristic model, not calibrated odds.
    prob=max(.01,min(.99,prob))
    side='UP' if z>0 else 'DOWN' if z<0 else 'NEUTRAL'
    aligned=bool(bias and bias.get('side')==side and not bias.get('pending') and bias.get('health','Healthy')=='Healthy')
    opposite=bool(bias and bias.get('side') not in (side,'NEUTRAL'))
    health='Mixed / near target' if abs(z)<1 else 'Trend conflicts with settlement' if opposite else 'Aligned / larger cushion' if aligned and abs(z)>=2 else 'Cushion present / unconfirmed trend'
    return dict(side=side,p=prob,z=z,health=health,delta=price-target,scale=scale)


def settlement_panel(radar,n,now,bias):
    start=pd.Timestamp.fromtimestamp(now,tz='UTC').floor(f'{n}min')
    end=start.timestamp()+60*n
    st.markdown('**Current-round settlement outlook**')
    opening=opening_feed_v57(); auto,error=opening.get(n,start)
    manual=st.checkbox('Manual target override',key=f'manual42_{n}_{int(start.timestamp())}')
    if auto and not manual:
        target=auto[0]; st.metric('Automatic price to beat',f'${target:,.2f}'); st.caption(auto[1])
    elif manual:
        target=st.number_input(f'Manual price to beat · {n}m',min_value=0.,value=0.,step=.01,format='%.2f',key=f'settle_target_{n}_{int(start.timestamp())}')
    else:
        target=0.; st.caption('Waiting for automatic opening price: '+error)
    with radar.feed.lock:
        oracle=radar.feed.oracle; last=radar.feed.trades[-1] if radar.feed.trades else None
        status=radar.feed.oracle_status; reconnects=radar.feed.oracle_reconnects
    now=time.time(); remaining=end-now
    max_age=3 if remaining<=30 else 8
    st.caption(f'Chainlink: {status} • connection attempts: {reconnects} • freshness limit: {max_age}s')
    if oracle and last and 0<=now-oracle[0]<=max_age and 0<=now-last[0]<=3:
        st.caption(f'Coinbase minus Chainlink: ${last[1]-oracle[1]:+,.2f} (asynchronous quotes)')
    allow_proxy=st.checkbox('Allow Coinbase proxy for paper research',value=False,key=f'proxy41_{n}')
    if n==60:
        oracle=opening.hourly(start)
        last=None
        allow_proxy=False
        st.caption('Hourly reference: Binance BTC/USDT candle close snapshot; receipt age only, not exchange event age.')
    if not target:
        st.caption('No verified target yet; settlement estimate paused. Manual override is optional.'); return
    proxy=False
    if not oracle or not 0<=now-oracle[0]<=max_age:
        if allow_proxy and remaining>30 and last and 0<=now-last[0]<=3:
            oracle=last; proxy=True; max_age=3
            st.warning('Coinbase proxy only — not the official reference. Disabled in final 30 seconds; excluded from settlement accuracy trials.')
        else:
            st.warning('Fresh Chainlink reference unavailable; no settlement estimate.'); return
    else:
        st.caption('Reference: Binance hourly candle snapshot' if n==60 else 'Reference: Chainlink spot (verify actual settlement rules).')
    data,_=radar.bg.get('candles',90)
    if data is None:
        st.caption('Waiting for historical volatility.'); return
    df,source=data
    r=np.log(df.close).diff().dropna()
    if len(r)<30: return
    sigma=max(float(r.tail(30).std()),float(r.tail(120).std()))
    result=settlement_read(oracle[1],target,end-now,now-oracle[0],sigma,bias,max_age=max_age)
    if result is None:
        st.caption('Settlement inputs unavailable or invalid.'); return
    st.metric('Current round direction',result['side'] if abs(result['z'])>=1 else 'NEUTRAL / close to target')
    st.write('Proxy research only' if proxy else result['health'])
    st.caption(f"Reference ${oracle[1]:,.2f} • target gap ${result['delta']:+,.2f} • {max(0,int(end-now))}s remaining • feed age {now-oracle[0]:.1f}s")
    st.caption(f"Experimental zero-drift UP estimate {result['p']:.1%} • cushion {result['z']:+.2f} volatility units • volatility source {source}. Not calibrated; verify official market rules and feed.")
    # One fixed lead-time sample per round, independent of next-round trials.
    if not proxy and not manual and n!=60 and 5<end-now<=15:
        trials=st.session_state.setdefault('settlement_v51_trials',{})
        key=f'{n}:{int(start.timestamp())}'
        trials.setdefault(key,dict(market_minutes=n,start=start.isoformat(),end=end,lead=end-now,target=target,reference=oracle[1],p_up=result['p'],direction=result['side'] if abs(result['z'])>=1 else 'NEUTRAL',trend=bias['side'] if bias else 'Unavailable',health=result['health'],outcome='Unresolved'))

def baseline_next_settlement_forecast(price, sigma, lead, n, bias, extra):
    """Experimental log-return forecast for [next open, next close].
    Shrunk, capped drift; no fitted parameters or calibrated probabilities.
    """
    if n not in (5,15,60) or not bias or not all(math.isfinite(x) for x in (price,sigma,lead)) or min(price,sigma,lead)<=0 or lead>60*n: return None
    sigma=max(sigma,.0001)
    windows=TREND_WINDOWS[n][:4]
    # Scale each observed move by its own volatility horizon; shrink extrapolation.
    available=[(float(np.clip(bias[k]/10000/(sigma*math.sqrt(w/60)),-2,2)),weight) for k,w,weight in zip(('fast','short','primary','broad'),windows,(.10,.25,.40,.25)) if bias.get(k) is not None and math.isfinite(bias[k])]
    if len(available)<2: return None
    coverage=sum(w for _,w in available)
    m=sum(v*w for v,w in available)/coverage
    signals={'momentum':(m,.50),'structure':(float(bias['structure']),.15)}
    for key,label,weight in [('pressure_signal','pressure',.15),('depth','liquidity',.08),('chart_signal','chart',.07)]:
        val=extra.get(key)
        if val is not None and math.isfinite(val): signals[label]=(float(np.clip(val,-1,1)),weight)
    if extra.get('sweep_confirmed'): signals['sweep']=(float(np.clip(extra.get('sweep_signal',0),-1,1)),.05)
    # Missing signals contribute no directional evidence; do not renormalize.
    score=sum(v*w for v,w in signals.values())
    total=sum(abs(v*w) for v,w in signals.values())
    agreement=abs(score)/total if total>1e-12 else 0.
    if bias.get('pending') or bias.get('health') in ('Weakening','Exhausted','Invalidated','Unconfirmed'): score*=.8
    if bias.get('partial'): score*=max(.5,coverage)
    # Attenuate evidence as the start gets farther away; cap at half a sigma.
    effect=float(np.clip(.5*score,-.5,.5))*math.exp(-lead/(60*n))
    open_move=float(np.clip(.20*m,-.35,.35))*sigma*math.sqrt(lead/60)
    opening=price*math.exp(open_move)
    spread=sigma*math.sqrt(n)
    ret=effect*spread
    closing=opening*math.exp(ret)
    p=.5*(1+math.erf(effect/math.sqrt(2)))
    threshold=.025 if sigma<.001 else .04
    side='UP' if effect>=threshold and agreement>=.25 else 'DOWN' if effect<=-threshold and agreement>=.25 else 'NEUTRAL'
    strength='High' if abs(effect)>=.25 and agreement>=.7 and not bias.get('partial') else 'Moderate' if abs(effect)>=.10 and agreement>=.5 and not bias.get('partial') else 'Low'
    if side=='NEUTRAL': strength='Mixed / weak'
    aligned=side==bias['side'] and not bias.get('pending') and bias.get('health','Healthy')=='Healthy'
    if n!=5: aligned=aligned and bias.get('label')=='Trend maintained'
    health='Aligned evidence' if aligned and abs(effect)>=.25 else 'Mixed / limited evidence'
    if side=='NEUTRAL': health='Uncertain / neutral'
    open_width=sigma*math.sqrt(lead/60)
    close_width=sigma*math.sqrt(n+lead/60)
    return dict(opening=opening,closing=closing,open_low=opening*math.exp(-open_width),open_high=opening*math.exp(open_width),close_low=closing*math.exp(-close_width),close_high=closing*math.exp(close_width),p_up=p,direction=side,health=health,score=score,signals=','.join(signals),delta=closing-opening,strength=strength,coverage=coverage,agreement=agreement)

def predictive_exhaustion(bias, extra, sigma):
    """Causal, volatility-normalized early warning; not a trained probability."""
    def val(d,k):
        x=d.get(k)
        return float(x) if x is not None and math.isfinite(x) else None
    primary=val(bias,'primary')
    if primary is None or abs(primary)<max(2., .35*sigma*10000*math.sqrt(135/60)):
        return dict(exhaustion_status='No established trend to assess',exhaustion_score=None,exhaustion_reasons='',exhaustion_groups=0,exhaustion_coverage=0,exhaustion_direction=0)
    sign=1 if primary>0 else -1
    fast,short=val(bias,'fast'),val(bias,'short')
    scale=max(sigma*10000,1.)
    # Compare nonoverlapping return rates rather than nested raw returns.
    reasons=[]; groups=[]; available=0
    if fast is not None and short is not None:
        available+=1
        recent=sign*short/(scale*math.sqrt(.5))
        older=sign*(primary-short)/(scale*math.sqrt(105/60))
        immediate=sign*fast/(scale*math.sqrt(5/60))
        hit=older>.35 and recent<.35*older and immediate<.15
        if hit: reasons.append('Price momentum decelerating'); groups.append('price')
    a,b=val(extra,'pressure_ratio_5'),val(extra,'pressure_ratio_60')
    c=val(extra,'pressure_ratio_30')
    if a is not None and b is not None and c is not None:
        available+=1
        hit=(sign*b>.25 and sign*a<.10 and sign*c<sign*b-.15) or (sign*a<-.30 and sign*c<-.15)
        if hit: reasons.append('Aggressive trade pressure fading or opposing'); groups.append('flow')
    depth=val(extra,'depth')
    if depth is not None:
        available+=1
        if sign*depth<-.30: reasons.append('Opposing displayed liquidity'); groups.append('book')
    structure=val(bias,'structure')
    chart=val(extra,'chart_1m_choch')
    sweep=val(extra,'sweep_signal') if extra.get('sweep_confirmed') else None
    if structure is not None or chart is not None or sweep is not None:
        available+=1
        if (chart is not None and sign*chart<0) or (sweep is not None and sign*sweep<0) or (structure is not None and sign*structure<0):
            reasons.append('Opposing structure or confirmed sweep'); groups.append('structure')
    # Price and structure are correlated: require flow or book corroboration for elevated risk.
    count=len(groups); independent=('flow' in groups or 'book' in groups)
    status='Insufficient exhaustion evidence' if available<2 else 'High exhaustion risk' if count>=3 and independent and 'price' in groups else 'Elevated exhaustion risk' if count>=2 and independent and ('price' in groups or 'structure' in groups) else 'Early warning' if count else 'No exhaustion warning'
    return dict(exhaustion_status=status,exhaustion_score=count/available if available else None,exhaustion_reasons='; '.join(reasons),exhaustion_groups=count,exhaustion_coverage=available,exhaustion_direction=sign)


def v45_next_settlement_forecast(price, sigma, lead, n, bias, extra):
    base=baseline_next_settlement_forecast(price,sigma,lead,n,bias,extra)
    if base is None or n!=5: return base
    out=dict(base); risk=predictive_exhaustion(bias,extra,sigma); out.update(risk)
    out.update(baseline_direction=base['direction'],baseline_p_up=base['p_up'],baseline_closing=base['closing'])
    # Only discount continuation of the trend under assessment; never force the opposite direction.
    factor={'High exhaustion risk':.25,'Elevated exhaustion risk':.55,'Early warning':.85}.get(risk['exhaustion_status'],1.)
    ret=math.log(base['closing']/base['opening'])
    if ret*risk['exhaustion_direction']<=0: factor=1.
    out['exhaustion_multiplier']=factor
    if factor<1:
        ret*=factor; effect=ret/(max(sigma,.0001)*math.sqrt(n))
        out['closing']=base['opening']*math.exp(ret); out['delta']=out['closing']-out['opening']
        width=max(sigma,.0001)*math.sqrt(n+lead/60)
        out['close_low']=out['closing']*math.exp(-width); out['close_high']=out['closing']*math.exp(width)
        out['p_up']=.5*(1+math.erf(effect/math.sqrt(2))); out['score']=base['score']*factor
        threshold=.025 if sigma<.001 else .04
        out['direction']='UP' if effect>=threshold and base['agreement']>=.25 else 'DOWN' if effect<=-threshold and base['agreement']>=.25 else 'NEUTRAL'
        out['strength']='Mixed / weak' if out['direction']=='NEUTRAL' else 'Low' if factor<=.55 else ('Moderate' if base['strength']=='High' else base['strength'])
        out['health']='Continuation discounted: '+risk['exhaustion_status']
    return out

def historical_projection_data(df):
    """Nonoverlapping completed five-minute returns; causal context at each opening."""
    c=pd.to_numeric(df.close,errors='coerce'); log=np.log(c.where(c>0))
    r=log.diff(); vol=r.rolling(15).std(); trend=(log-log.shift(5))/(vol*np.sqrt(5))
    future=log.shift(-5)-log
    sample=pd.DataFrame({'move':future,'vol':vol,'trend':trend}).replace([np.inf,-np.inf],np.nan).dropna()
    # Sample at five-minute boundaries, avoiding overlapping outcome windows.
    sample=sample[sample.index.minute%5==4]
    return sample.tail(100)

@st.cache_data(ttl=30,show_spinner=False)
def projection_history(df):
    return historical_projection_data(df)

def closing_error_correction(trials, now, proxy, source):
    # One resolved 10-second checkpoint per round, never use future outcomes.
    rows={}
    for r in trials.values():
        if r.get('market_minutes')!=5 or r.get('checkpoint')!=10 or r.get('proxy')!=proxy or r.get('source')!=source or r.get('end',float('inf'))>=now: continue
        if not r.get('actual_close') or not r.get('actual_open') or r.get('raw_delta') is None: continue
        actual=math.log(r['actual_close']/r['actual_open']); predicted=r.get('raw_log_move')
        if predicted is not None and math.isfinite(actual-predicted): rows[r['start']]=(r['end'],actual-predicted)
    errors=[e for _,e in sorted(rows.values())][-60:]
    if len(errors)<20: return 0.,len(errors)
    return float(np.median(errors))*len(errors)/(len(errors)+40),len(errors)

def next_settlement_forecast(price,sigma,lead,n,bias,extra,history=None,correction=0.,correction_n=0):
    base=v45_next_settlement_forecast(price,sigma,lead,n,bias,extra)
    if base is None or n!=5: return base
    out=dict(base); opening=base['opening']; old=math.log(base['closing']/opening)
    # Volatility adaptation and a conservative empirical prior. Small samples receive little weight.
    sigma=max(float(sigma),.0001); width=sigma*math.sqrt(5)
    hist=history if history is not None else pd.DataFrame()
    count=len(hist); chosen=hist
    primary=float(bias.get('primary') or 0)/10000
    if count:
        regime=primary/(sigma*math.sqrt(2.25))
        chosen=hist[(abs(hist.trend-regime)<=1.0)&(hist.vol>=sigma*.5)&(hist.vol<=sigma*2)]
    k=len(chosen); empirical=0.; hist_width=width
    if k>=5:
        scaled=np.asarray(chosen.move/np.maximum(chosen.vol,.0001)*sigma,dtype=float)
        empirical=float(np.median(scaled)); hist_width=max(width*.6,float(np.std(scaled)))
    weight=min(.40,k/(k+30)) if k>=5 else 0.
    width=(1-weight)*width+weight*hist_width
    # VWAP distance if available; otherwise primary displacement is a weak proxy.
    vwap=extra.get('vwap_60'); displacement=primary
    if vwap is not None and math.isfinite(vwap) and vwap>0: displacement=math.log(price/vwap)
    reversion=float(np.clip(-.12*displacement,-.35*width,.35*width))
    continuation=float(np.clip(old,-.5*width,.5*width)); consolidation=0.; reversal=reversion
    risk=base.get('exhaustion_status',''); reverse_weight={'High exhaustion risk':.45,'Elevated exhaustion risk':.30,'Early warning':.20}.get(risk,.15)
    flat_weight=.35; cont_weight=1-flat_weight-reverse_weight
    raw=(1-weight)*(cont_weight*continuation+reverse_weight*reversal)+weight*float(np.clip(empirical,-width,width))
    corrected=float(np.clip(raw+np.clip(correction,-.25*width,.25*width),-.65*width,.65*width))
    # Deterministic seeded Monte Carlo: common random numbers avoid display flicker.
    rng=np.random.default_rng(4605); draws=2048
    scenario=rng.choice(3,draws,p=[cont_weight,flat_weight,reverse_weight]); means=np.array([continuation,consolidation,reversal])
    centers=(1-weight)*means[scenario]+weight*float(np.clip(empirical,-width,width))
    centers+=corrected-raw
    returns=centers+width*rng.standard_normal((draws,5)).sum(axis=1)/math.sqrt(5)
    opening_noise=sigma*math.sqrt(lead/60)*rng.standard_normal(draws)
    closes=opening*np.exp(returns+opening_noise)
    closing=opening*math.exp(corrected); p=float(np.mean(returns>=0)); lo,hi=np.quantile(closes,[.1,.9])
    direction='UP' if p>=.52 else 'DOWN' if p<=.48 else 'NEUTRAL'
    strength='Moderate' if abs(p-.5)>=.10 and k>=5 else 'Low'
    if direction=='NEUTRAL': strength='Mixed / weak'
    out.update(v45_closing=base['closing'],v45_direction=base['direction'],v45_p_up=base['p_up'],closing=closing,delta=closing-opening,close_low=float(lo),close_high=float(hi),p_up=p,direction=direction,strength=strength,health='Experimental scenario mixture; '+risk,history_count=count,similar_count=k,history_weight=weight,scenario_cont=opening*math.exp(continuation),scenario_flat=opening,scenario_rev=opening*math.exp(reversal),raw_delta=opening*math.expm1(raw),raw_log_move=raw,correction_bps=(corrected-raw)*10000,correction_n=correction_n,simulation_count=draws)
    return out

@st.cache_data(ttl=20,show_spinner=False)
def forecast_chart(df):
    return chart_intelligence(df)

def ml5_features(df):
    d=df[['open','high','low','close','volume']].apply(pd.to_numeric,errors='coerce').sort_index().asfreq('min')
    d=d.where(np.isfinite(d)); c=np.log(d.close.where(d.close>0)); r=c.diff(); v=d.volume.where(d.volume>=0)
    x=pd.DataFrame(index=d.index)
    for k in (1,2,3,5,10,15,30): x[f'return{k}']=c.diff(k)
    for k in (5,15,30): x[f'vol{k}']=r.rolling(k).std()
    x['acceleration']=r.rolling(3).mean()-r.rolling(10).mean()
    x['range']=np.log(d.high.where(d.high>0)/d.low.where(d.low>0)).rolling(5).mean()
    x['body']=np.log(d.close/d.open).rolling(3).mean()
    x['volume_ratio']=v.rolling(3).mean()/(v.rolling(30).mean()+1e-12)
    x['vwap_gap']=np.log(d.close/(d.close.mul(v).rolling(15).sum()/v.rolling(15).sum()))
    x['efficiency']=c.diff(10)/(r.abs().rolling(10).sum()+1e-12)
    x['position']=(d.close-d.low.rolling(15).min())/(d.high.rolling(15).max()-d.low.rolling(15).min()+1e-12)
    return x.replace([np.inf,-np.inf],np.nan)

def ml5_dataset(df):
    d=df.sort_index().asfreq('min'); x=ml5_features(d)
    # t is candle OPEN timestamp. At boundary B, last usable candle is B-2min.
    # Its close is B-1min, available before the 10-second checkpoint.
    y=np.log(d.close.shift(-6)/d.open.shift(-2))
    valid=d.close.notna().rolling(7).sum().shift(-6)==7
    mask=(x.index.minute%5==3)&valid
    return x.assign(move=y).loc[mask].dropna()

def ml5_train(df):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression,Ridge
    from sklearn.metrics import brier_score_loss,mean_absolute_error
    a=ml5_dataset(df); n=len(a)
    if n<1000: raise ValueError(f'Only {n} valid historical rounds; need 1000 or more.')
    cut=int(n*.8); train=a.iloc[:cut-2]; test=a.iloc[cut:]; X=train.drop(columns='move'); T=test.drop(columns='move'); y=(train.move>=0).astype(int); Y=(test.move>=0).astype(int)
    if y.nunique()<2: raise ValueError('Training labels lack both directions.')
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000)); reg=make_pipeline(StandardScaler(),Ridge(alpha=100.))
    clf.fit(X,y); reg.fit(X,train.move); p=clf.predict_proba(T)[:,1]; pred=reg.predict(T)
    cont=(T.return5>=0).astype(int); rev=1-cont; majority=int(y.mean()>=.5)
    metrics={'train':len(train),'test':len(test),'accuracy':float(np.mean((p>=.5)==Y)), 'continuation':float(np.mean(cont==Y)), 'reversal':float(np.mean(rev==Y)), 'majority':float(np.mean(majority==Y)), 'brier':float(brier_score_loss(Y,p)), 'mae_bps':float(mean_absolute_error(test.move,pred)*10000),'flat_bps':float(np.mean(abs(test.move))*10000),'test_start':str(test.index[0]),'test_end':str(test.index[-1])}
    # No refit on held-out data: live model is exactly the evaluated model.
    return clf,reg,metrics

@st.cache_data(ttl=86400,show_spinner=False)
def ml5_download(day):
    import time as _time
    end=pd.Timestamp(day,tz='UTC'); start=end-pd.Timedelta(days=14); rows=[]; cursor=start
    while cursor<end:
        stop=min(cursor+pd.Timedelta(minutes=299),end)
        for attempt in range(3):
            try:
                resp=requests.get(BASE+'/candles',params={'granularity':60,'start':cursor.isoformat(),'end':stop.isoformat()},timeout=10); resp.raise_for_status(); batch=resp.json()
                if not isinstance(batch,list): raise ValueError('Unexpected candle response')
                rows.extend(batch); break
            except (requests.RequestException,ValueError):
                if attempt==2: raise
                _time.sleep(1+attempt)
        cursor=stop; _time.sleep(.15)
    d=pd.DataFrame(rows,columns=['time','low','high','open','close','volume']); d['time']=pd.to_datetime(d.time,unit='s',utc=True)
    d=d.drop_duplicates('time').set_index('time').sort_index().apply(pd.to_numeric,errors='coerce')
    return d.loc[(d.index>=start)&(d.index<end)]

def ml5_training_panel():
    st.markdown('### V5.0 · Five-minute machine learning research')
    st.caption('Train on 14 days of Coinbase BTC/USD minute candles (~4,000 possible rounds). Labels are exchange candle outcomes, not verified Polymarket outcomes. Training is optional and may take multiple API requests.')
    if st.button('Train / evaluate V5 model',key='ml5_train'):
        try:
            with st.spinner('Downloading completed historical candles and fitting models…'):
                d=ml5_download(pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d')); st.session_state['ml5_model']=ml5_train(d)
        except Exception as e: st.error('Training unavailable: '+str(e))
    model=st.session_state.get('ml5_model')
    if model:
        m=model[2]; st.write(f"Chronological holdout: {m['train']} training / {m['test']} test rounds; {m['test_start']} to {m['test_end']}")
        st.write(f"ML accuracy {m['accuracy']:.1%} | continuation {m['continuation']:.1%} | reversal {m['reversal']:.1%} | majority baseline {m['majority']:.1%}")
        st.write(f"Brier {m['brier']:.4f} (50% baseline 0.25) | movement MAE {m['mae_bps']:.2f} bps vs zero movement {m['flat_bps']:.2f} bps")
        if m['accuracy']<=max(m['continuation'],m['reversal'],m['majority']) or m['brier']>=.25: st.warning('No demonstrated directional advantage over the simple baselines on this holdout.')
    else: st.info('No trained model in this session. V4.6 remains available.')

def ml5_live(df,start,source):
    model=st.session_state.get('ml5_model');
    if model is None: return None
    if source!='Coinbase Exchange': return None
    # Match the exact historical feature timestamp, never substitute a newer candle.
    t=start-pd.Timedelta(minutes=2); f=ml5_features(df.loc[df.index<=t]); row=f.reindex([t])
    if row.isna().any(axis=None): return None
    clf,reg,_=model; p=float(clf.predict_proba(row)[0,1]); move=float(reg.predict(row)[0]); return p,move,float(row.return5.iloc[0])


def opening_precision(price, sigma, lead, hist, now, offset=0., correction=0.):
    """Shrink recent velocity toward zero; ranges are heuristic."""
    rates=[]
    if hist and 0<=now-hist[-1][0]<=4:
        t,p=hist[-1]
        for w in (1,3,5,10,30):
            prior=next((x for x in reversed(hist) if w<=t-x[0]<=w+3),None)
            if prior and prior[1]>0: rates.append(math.log(p/prior[1])/(t-prior[0]))
    velocity=float(np.median(rates)) if rates else 0.
    acceleration=(rates[0]-rates[-1]) if len(rates)>=3 else 0.
    h=min(lead,30.)
    drift=float(np.clip((.35*velocity+.10*acceleration)*h,-.65*sigma*math.sqrt(lead/60),.65*sigma*math.sqrt(lead/60)))
    center=(price+offset)*math.exp(drift)+correction
    width=max(.01,center*sigma*math.sqrt(max(lead,1)/60))
    return center,max(.01,center-width),center+width


def opening_bias_v57(trials,n,source,lead,now):
    # One resolved observation per round, comparable source and lead window.
    unique={}
    for r in trials.values():
        if r.get('market_minutes')==n and r.get('source')==source and r.get('actual_open') and r.get('end',now)>=0 and r['end']<now and abs(r.get('lead',999)-lead)<=5 and 'opening_raw57' in r:
            unique[r['start']]=r
    rows=list(unique.values())[-60:]
    if len(rows)<10: return 0.,len(rows)
    errors=[r['actual_open']-r['opening_raw57'] for r in rows]
    return float(np.clip(np.median(errors)*.5,-20,20)),len(rows)


def stable_target(plan, book, bias, now, end, key, base, fee):
    """Session-local hysteresis; never retain stale or invalid targets."""
    store=st.session_state.setdefault('cashout_memory57',{})
    for k in list(store):
        if store[k]['end']<=now: store.pop(k,None)
    if plan is None or not bias or not 0<=now-book['ts']<=15:
        store.pop(key,None); return plan
    old=store.get(key); out=dict(plan)
    invalid=bool(bias.get('pending')) or plan['status'].startswith('No positive') or 'weakening' in plan['status'].lower() or 'downside' in plan['status'].lower() or 'target reached' in plan['status'].lower() or 'does not cover' in plan['status'].lower() or end-now<=60
    if invalid:
        store.pop(key,None); out['memory']='Reassessed / invalidated'; return out
    if old and old['side']==bias.get('side') and book['bid']<old['plan']['target'] and now-old['time']<30 and abs(plan['target']-old['plan']['target'])<.06 and book['bid']>=old['bid']-.04 and old['plan']['target']>base+fee:
        for k in ('target','lower','upper'): out[k]=old['plan'][k]
        out['net']=out['target']-base-fee; out['memory']='Maintained'; return out
    out['memory']='New / refreshed'; store[key]=dict(plan=out.copy(),time=now,end=end,side=bias.get('side'),bid=book['bid']); return out


def movement_scenarios(row,n,bias,now,shares,fee,settlement=None):
    """Conditional bid/ask scenarios, not predicted turning-point timestamps."""
    if not row or not bias or bias.get('side') not in ('UP','DOWN') or bias.get('pending'): return []
    market,books,hist=row; side=bias['side'].lower(); b=books[side]; j=2 if side=='up' else 3
    h={5:90,15:240,60:600}[n]; remaining=market['end']-now
    if remaining<60 or not 0<=now-b['ts']<=15 or b['bs']<shares or b['az']<shares or b['ask']-b['bid']>.04: return []
    recent=[x for x in hist if 0<=now-x[0]<=min(h,180)]
    if len(recent)<8 or recent[-1][0]-recent[0][0]<20 or any(y[0]-x[0]>12 for x,y in zip(recent,recent[1:])): return []
    if settlement and settlement['side'] not in (side.upper(),'NEUTRAL'): return []
    sign=1 if side=='up' else -1
    if sign*float(bias.get('primary') or 0)<=0 or sign*float(bias.get('broad') or 0)<=0: return []
    vals=np.array([x[j] for x in recent]); mid=(b['bid']+b['ask'])/2; spread=b['ask']-b['bid']
    swing=float(np.quantile(vals,.9)-np.quantile(vals,.1))
    if swing<.015: return []
    dip=float(np.clip(mid-.5*swing+spread/2,.01,.99)); recovery=float(np.clip(mid+.65*swing-spread/2,.01,.99))
    if recovery-dip-fee<.02: return []
    out=[dict(side=side.upper(),dip=dip,target=recovery,horizon=min(h,int(remaining)),settlement=settlement['side'] if settlement else 'Unverified',kind='Conditional pullback / recovery')]
    return out


def scenario_panel(radar,row,n,bias,now,shares,fee,data):
    settlement=None
    if row and data:
        start=pd.Timestamp.fromtimestamp(now,tz='UTC').floor(f'{n}min')
        opening=opening_feed_v57(); target,_=opening.get(n,start)
        with radar.feed.lock: tick=radar.feed.oracle
        if n==60: tick=opening.hourly(start)
        if target and tick and 0<=now-tick[0]<=3:
            sigma=float(np.log(data[0].close).diff().dropna().tail(60).std())
            settlement=settlement_read(tick[1],target[0],row[0]['end']-now,now-tick[0],sigma,bias)
    scenarios=movement_scenarios(row,n,bias,now,shares,fee,settlement)
    if not scenarios: st.caption('No supported major-movement scenario; waiting for aligned structure and fresh quotes.'); return
    m=scenarios[0]
    records=st.session_state.setdefault('movement_trials57',{})
    key=row[0]['slug']+':'+m['side']
    m=records.setdefault(key,dict(m,created=now,end=row[0]['end'],shares=shares,fee=fee,dip_seen=None,recovery_seen=None))
    if now>=m['created']+m['horizon']:
        st.caption('Scenario observation window completed; no new scenario for this side.'); return
    st.write(f"{m['side']} · {m['kind']}")
    st.caption(f"Anticipated dip ask: {m['dip']:.1%} · recovery bid: {m['target']:.1%} · {max(0,int(m['created']+m['horizon']-now))}s left to observe")
    st.caption(f"Current settlement: {settlement['side'] if settlement else 'Unverified'} · conditional scenario, not a timed or trained forecast.")


def update_movement_trials(rows,now,shares):
    for key,r in st.session_state.get('movement_trials57',{}).items():
        if now>min(r['end'],r['created']+r['horizon']): continue
        for row in rows.values():
            if key!=row[0]['slug']+':'+r['side']: continue
            b=row[1][r['side'].lower()]
            if not 0<=now-b['ts']<=15: continue
            if r['dip_seen'] is None and b['az']>=r['shares'] and b['ask']<=r['dip']: r['dip_seen']=now-r['created']
            elif r['dip_seen'] is not None and r['recovery_seen'] is None and b['bs']>=r['shares'] and b['bid']>=r['target']: r['recovery_seen']=now-r['created']

def next_settlement_panel(radar,n,now,bias,start,extra,data):
    st.markdown('**Next-round settlement forecast**')
    now=time.time()
    lead=start.timestamp()-now
    st.caption('Forecast for '+start.tz_convert('America/New_York').strftime('%I:%M:%S %p ET')+' → '+(start+pd.Timedelta(minutes=n)).tz_convert('America/New_York').strftime('%I:%M:%S %p ET'))
    if lead<=0:
        st.caption('Round rolled over; awaiting next refresh.'); return
    if data is None:
        st.caption('Unavailable: historical volatility data missing.'); return
    if bias is None:
        bias=radar.partial_bias(n,now,data)
        if bias is None:
            st.caption('Unavailable: fewer than two reliable momentum windows or stale live samples.'); return
        st.caption('Partial trend history: lower signal strength; full trend state unchanged.')
    df,candle_source=data
    if now-df.index[-1].timestamp()>150:
        st.caption('Historical candles stale.'); return
    with radar.feed.lock:
        tick=radar.feed.oracle; last=radar.feed.trades[-1] if radar.feed.trades else None
    source='Chainlink'; proxy=False
    if n==60:
        tick=opening_feed_v57().hourly(start-pd.Timedelta(minutes=n)); source='Binance BTC/USDT snapshot (receipt age)'
    if not tick or not 0<=now-tick[0]<=3:
        if last and 0<=now-last[0]<=3:
            tick=last; proxy=True; source='Coinbase BTC/USD proxy'
        else:
            st.caption('No fresh reference or proxy price.'); return
    r=np.log(df.close).diff().dropna()
    if len(r)<15:
        st.caption('Unavailable: fewer than 15 historical returns.'); return
    sigma=max(float(r.tail(30).std()),float(r.tail(120).std()))
    if n==5:
        hist=projection_history(df)
        correction,correction_n=closing_error_correction(st.session_state.get('next51_trials',{}),now,proxy,source)
        f=next_settlement_forecast(tick[1],sigma,lead,n,bias,extra,hist,correction,correction_n)
    else: f=baseline_next_settlement_forecast(tick[1],sigma,lead,n,bias,extra)
    if f is None:
        st.caption('Unavailable: invalid price, volatility or momentum inputs.'); return
    with radar.lock:
        hist57=list(radar.btc_history); offsets57=[v for t,v in radar.offsets57[n] if 0<=now-t<=60]
    offset57=float(np.median(offsets57)) if proxy and len(offsets57)>=5 else 0.
    source57=source+(' / synchronized' if proxy and len(offsets57)>=5 else '')
    corr57,count57=opening_bias_v57(st.session_state.get('next51_trials',{}),n,source57,lead,now)
    raw57,_,_=opening_precision(tick[1],sigma,lead,hist57,now,offset57)
    op,lo,hi=opening_precision(tick[1],sigma,lead,hist57,now,offset57,corr57)
    previous=f['opening']; ratio=op/previous
    f.update(opening_raw57=raw57,opening_previous57=previous,opening=op,open_low=lo,open_high=hi,closing=f['closing']*ratio,close_low=f['close_low']*ratio,close_high=f['close_high']*ratio)
    f['delta']=f['closing']-op
    source=source57
    st.metric('Next round settlement direction',f['direction'])
    st.caption(f"Signal strength: {f['strength']} • momentum coverage {f['coverage']:.0%} • directional agreement {f['agreement']:.0%}. Heuristic, not calibrated confidence.")
    st.write(f['health'] + (' · proxy research only' if proxy else ''))
    a,b=st.columns(2)
    a.metric('Estimated opening',f"${f['opening']:,.2f}")
    b.metric('Estimated closing',f"${f['closing']:,.2f}",f"${f['delta']:+,.2f} vs open")
    st.caption(f"Illustrative opening range ${f['open_low']:,.2f}–${f['open_high']:,.2f} | closing range ${f['close_low']:,.2f}–${f['close_high']:,.2f}")
    st.caption(f"Experimental UP estimate {f['p_up']:.1%} • {lead:.0f}s to opening • {source} • volatility: {candle_source}. Not calibrated; ranges are not validated prediction intervals.")
    st.caption(f'Opening precision: offset ${offset57:+.2f} · learned correction ${corr57:+.2f} ({count57} comparable rounds).')
    if proxy: st.warning('Proxy prices may differ from official settlement. Not an official target.')
    ml=None
    if n==5:
        ml=ml5_live(df,start,candle_source)
        if ml is None: st.caption('V5 ML: awaiting trained model and matching completed Coinbase candle (available in final minute).')
        else:
            p,move,recent=ml
            st.markdown('**V5 learned forecast · Coinbase proxy research**')
            st.metric('V5 direction','UP' if p>=.55 else 'DOWN' if p<=.45 else 'NEUTRAL')
            st.caption(f'Model UP estimate {p:.1%} (uncalibrated) | predicted open-to-close move {move*10000:+.2f} bps | continuation {"UP" if recent>=0 else "DOWN"} | reversal {"DOWN" if recent>=0 else "UP"} | V4.6 {f["direction"]}')
            st.caption(f'Illustrative closing price using V4.6 estimated opening: ${f["opening"]*math.exp(move):,.2f}.')
    checkpoint=forecast_checkpoint(lead)
    if checkpoint is not None:
        trials=st.session_state.setdefault('next51_trials',{})
        key=f'{n}:{int(start.timestamp())}:{checkpoint}'
        if ml is not None: f.update(ml_p_up=ml[0],ml_direction='UP' if ml[0]>=.55 else 'DOWN' if ml[0]<=.45 else 'NEUTRAL',ml_closing=f['opening']*math.exp(ml[1]))
        trials.setdefault(key,dict(f,checkpoint=checkpoint,market_minutes=n,start=start.isoformat(),end=start.timestamp()+60*n,lead=lead,source=source,proxy=proxy,trend=bias['side'],reference=tick[1],outcome='Unresolved',actual_open=None,actual_close=None))

def forecast_checkpoint(lead):
    for checkpoint in (5,10,15,30):
        if checkpoint-5<lead<=checkpoint: return checkpoint
    return None

def next_trials_panel(now):
    st.markdown('### Next-round settlement forecast trials (5m / 15m / 1h)')
    trials=st.session_state.get('next51_trials',{})
    for key,r in list(trials.items())[-30:]:
        if now<r['end']: continue
        with st.expander(f"{r['market_minutes']}m | {r['start']} | {r['checkpoint']}s | {r['direction']}"):
            a=st.number_input('Official opening (0 = unknown)',min_value=0.,value=float(r['actual_open'] or 0),format='%.2f',key='n43open'+key)
            b=st.number_input('Official closing (0 = unknown)',min_value=0.,value=float(r['actual_close'] or 0),format='%.2f',key='n43close'+key)
            r['actual_open']=a or None; r['actual_close']=b or None
            r['outcome']=st.selectbox('Verified official outcome (check market rules)', ['Unresolved','UP','DOWN'],index=['Unresolved','UP','DOWN'].index(r['outcome']),key='n43out'+key)
    for n in (5,15,60):
        for proxy in (False,True):
          for checkpoint in (30,15,10,5):
            rows=[r for r in trials.values() if r['market_minutes']==n and r['proxy']==proxy and r['checkpoint']==checkpoint]
            rr=[r for r in rows if r['outcome']!='Unresolved']; dd=[r for r in rr if r['direction']!='NEUTRAL']
            if not rows: continue
            label=f'{n}m / {checkpoint}s '+('proxy' if proxy else 'reference')
            if rr:
                brier=sum((r['p_up']-int(r['outcome']=='UP'))**2 for r in rr)/len(rr)
                st.caption(f"{label}: {sum(r['direction']==r['outcome'] for r in dd)}/{len(dd)} directional correct; {len(rr)-len(dd)} neutral; Brier {brier:.3f} (0.25 = constant 50% baseline).")
                if n==5:
                    mp=[r for r in rr if 'ml_p_up' in r]
                    if mp:
                        md=[r for r in mp if r['ml_direction']!='NEUTRAL']; vd=[r for r in mp if r['direction']!='NEUTRAL']
                        st.caption(f'V5 vs V4.6 paired {len(mp)}: directional correct {sum(r["ml_direction"]==r["outcome"] for r in md)}/{len(md)} vs {sum(r["direction"]==r["outcome"] for r in vd)}/{len(vd)}; Brier {np.mean([(r["ml_p_up"]-int(r["outcome"]=="UP"))**2 for r in mp]):.3f} vs {np.mean([(r["p_up"]-int(r["outcome"]=="UP"))**2 for r in mp]):.3f}')
                    paired=[r for r in rr if 'v45_direction' in r]
                    if paired:
                        bd=[r for r in paired if r['v45_direction']!='NEUTRAL']; nd=[r for r in paired if r['direction']!='NEUTRAL']
                        both=[r for r in paired if r['direction']!='NEUTRAL' and r['v45_direction']!='NEUTRAL']
                        bb=sum((r['v45_p_up']-int(r['outcome']=='UP'))**2 for r in paired)/len(paired)
                        nb=sum((r['p_up']-int(r['outcome']=='UP'))**2 for r in paired)/len(paired)
                        st.caption(f"Paired V4.5 vs V4.6 ({len(paired)}): {sum(r['v45_direction']==r['outcome'] for r in bd)}/{len(bd)} vs {sum(r['direction']==r['outcome'] for r in nd)}/{len(nd)} directional correct; Brier {bb:.3f} vs {nb:.3f}; both directional: {len(both)}.")
            for k in ('open','close'):
                matched=[r for r in rows if r['actual_'+k] is not None]
                if matched:
                    pred='opening' if k=='open' else 'closing'
                    mae=sum(abs(r[pred]-r['actual_'+k]) for r in matched)/len(matched)
                    base=sum(abs(r['reference']-r['actual_'+k]) for r in matched)/len(matched)
                    st.caption(f'{label} {k} MAE ${mae:.2f} vs unchanged-price baseline ${base:.2f} ({len(matched)} rounds)')
                    if k=='open':
                        paired=[r for r in matched if 'opening_previous57' in r]
                        if paired: st.caption(f'V5.7 vs original opening MAE: ${np.mean([abs(r["opening"]-r["actual_open"]) for r in paired]):.2f} vs ${np.mean([abs(r["opening_previous57"]-r["actual_open"]) for r in paired]):.2f} ({len(paired)} paired rounds)')
    if trials: st.download_button('Export next-round forecast CSV',pd.DataFrame(list(trials.values())).to_csv(index=False),'next_settlement_v51.csv','text/csv')
    st.caption('First available forecast in each 5-second window ending at 30, 15, 10 and 5 seconds remaining, while dashboard is active. Missed windows are not backfilled. Checkpoints within a round are correlated. Enter verified outcomes manually. Session storage only; export before closing.')


def scalp_stats(positions):
    closed=sorted((p for p in positions if p.get('status') in ('Closed','Settled') and p.get('pnl') is not None),key=lambda p:p.get('exit_time',p['time']))
    pnl=[float(p['pnl']) for p in closed]
    equity=np.r_[0.,np.cumsum(pnl)]
    drawdown=float(np.max(np.maximum.accumulate(equity)-equity))
    cost=sum(p['entry']*p['shares'] for p in closed)
    wins=sum(x>0 for x in pnl); losses=sum(x<0 for x in pnl)
    durations=[p['exit_time']-p['time'] for p in closed if 'exit_time' in p]
    return dict(count=len(closed),wins=wins,losses=losses,flat=len(closed)-wins-losses,net=sum(pnl),cost=cost,roi=100*sum(pnl)/cost if cost else None,drawdown=drawdown,fees=sum(p['fee']*p['shares'] for p in closed),spread=sum(p.get('entry_spread',0)*p['shares'] for p in closed),mean_hold=sum(durations)/len(durations) if durations else None,equity=equity.tolist())


def scalp_analytics(positions):
    st.markdown('### V5.4 · Scalping performance analytics')
    st.caption('Session-only paper results. Returns use cumulative entry cost, not account equity. Drawdown is realized P/L only; open and unresolved positions are excluded.')
    table=[]
    for label,subset in [('All markets',positions),('5 minutes',[p for p in positions if p['n']==5]),('15 minutes',[p for p in positions if p['n']==15]),('1 hour',[p for p in positions if p['n']==60])]:
        a=scalp_stats(subset)
        table.append({'Market':label,'Completed':a['count'],'Open':sum(p['status']=='Open' for p in subset),'Unresolved':sum(p['status']=='Expired – unresolved' for p in subset),'Wins / losses / flat':f"{a['wins']} / {a['losses']} / {a['flat']}",'Win rate':f"{100*a['wins']/a['count']:.1f}%" if a['count'] else '—','Net P/L ($)':round(a['net'],2),'Return on entry cost':f"{a['roi']:.2f}%" if a['roi'] is not None else '—','Realized max drawdown ($)':round(a['drawdown'],2),'Assumed fees ($)':round(a['fees'],2),'Entry spread cost estimate ($)':round(a['spread'],2),'Mean holding seconds':round(a['mean_hold'],1) if a['mean_hold'] is not None else None})
    st.dataframe(pd.DataFrame(table),hide_index=True)
    a=scalp_stats(positions)
    if a['count']:
        st.line_chart(pd.DataFrame({'Realized cumulative P/L ($)':a['equity']}))
    if positions:
        st.download_button('Export analytics summary CSV',pd.DataFrame(table).to_csv(index=False),'scalp_summary_v54.csv','text/csv')
    st.caption('Entry spread estimate is diagnostic only; do not subtract it again from ask-to-bid P/L. Observed peak/trough bids only cover fresh, sufficiently sized quotes while dashboard is active; they are not guaranteed fills. No automatic orders; exit review notices are experimental.')


def scalp_projection(hist,book,n,side,bias,now,end,shares,fee,low,high,pre=False):
    if not hist or not bias or side not in ('up','down') or not 0<=now-book['ts']<=15 or end<=now: return None
    j=2 if side=='up' else 3
    t=hist[-1][0]
    if not 0<=now-t<=15: return None
    w={5:15,15:30,60:60}[n]
    recent=[x for x in hist if 0<=t-x[0]<=w*2]
    if len(recent)<5 or any(b[0]-a[0]>12 for a,b in zip(recent,recent[1:])): return None
    prior=next((x for x in reversed(recent) if w<=t-x[0]<=w+10),None)
    if prior is None: return None
    mid=(book['bid']+book['ask'])/2; spread=book['ask']-book['bid']
    change=hist[-1][j]-prior[j]; sign=1 if side=='up' else -1
    aligned=bias.get('side')==side.upper() and not bias.get('pending')
    fast=sign*float(bias.get('fast') or 0)
    if pre: horizons={5:(15,30,60,120),15:(30,60,180,300),60:(60,180,300,600)}[n]
    else: horizons={5:(15,30,60,120),15:(30,60,180,300),60:(60,180,300,600)}[n]
    projections=[]
    for h in horizons:
        if h>=end-now: continue
        # Heuristic extrapolation, damped and capped; not a trained probability.
        projected_mid=float(np.clip(mid+np.clip(change*.45*math.sqrt(h/w),-.12,.12),.01,.99))
        bid=float(np.clip(projected_mid-spread/2,0,1))
        width=min(.25,max(spread,.02,float(np.std([x[j] for x in recent]))*math.sqrt(h/w)))
        projections.append(dict(seconds=h,bid=bid,lower=max(0,bid-width),upper=min(1,bid+width)))
    if not projections: return None
    best=projections[min(2,len(projections)-1)]; net=best['bid']-book['ask']-fee
    cap=best['bid']-fee-.02 # illustrative 2 percentage-point net cushion
    entry_low=max(low/100,book['bid']); entry_high=min(high/100,cap)
    enough=book['az']>=shares and book['bs']>=shares
    status='Observe / no confirmed setup'
    if not enough or spread>.04: status='Wait — thin liquidity / wide spread'
    elif not aligned: status='Wait — underlying trend not aligned'
    elif change<=-.015 or fast < -1: status='Weakening / pullback — reassess'
    elif change>=.015 and fast>1 and net>=.02 and entry_low<=book['ask']<=entry_high: status='Paper entry candidate'
    elif change>=.015 and book['ask']>entry_high: status='Wait — price above experimental entry ceiling'
    elif aligned and fast>=0 and abs(change)<.015: status='Trend maintained / awaiting contract acceleration'
    return dict(status=status,change=change,projections=projections,entry_low=entry_low,entry_high=entry_high,net=net,aligned=aligned)


def cashout_plan(f, book, bias, now, end, fee, entry=None, peak=None, shares=1, pre=False):
    # Research-only bid projection; never treat a target as a guaranteed fill.
    if not f or not bias or not 0 <= now-book['ts'] <= 15 or end <= now or not f['projections']:
        return None
    bid, ask = float(book['bid']), float(book['ask'])
    if not 0 <= bid <= ask <= 1 or book['bs'] < shares or (entry is None and book['az'] < shares) or ask-bid > .04:
        return None
    base = ask if entry is None else float(entry)
    selected = f['projections'][min(2,len(f['projections'])-1)]
    weakening = not f['aligned'] or f['change'] < -.015 or bool(bias.get('pending'))
    # Shorter projection when evidence weakens or expiration approaches.
    if weakening or (not pre and end-now <= 60): selected=f['projections'][0]
    target=float(selected['bid'])
    if weakening: target=min(target,bid)
    lo=min(target,float(selected['lower'])); hi=max(target,min(1.,float(selected['upper'])))
    if weakening: hi=min(hi,bid); lo=min(lo,hi); target=min(target,hi)
    review=max(0., base-.04, (float(peak)-.04) if peak is not None else 0.)
    review=min(1.,review)
    status='Observe projected bid only'
    if entry is not None:
        if end-now<=30: status='Paper exit review — expiry approaching'
        elif weakening: status='Paper exit review — weakening trend / quote'
        elif bid<=review: status='Paper exit review — downside / trailing level'
        elif bid>=target and bid-base-fee>0: status='Paper exit review — dynamic target reached'
        elif target<=base+fee: status='Paper exit review — projected bid does not cover costs'
        else: status='Monitor paper position'
    elif weakening or target<=base+fee: status='No positive projected net opportunity'
    return dict(target=target,lower=lo,upper=hi,review=review,net=target-base-fee,status=status,horizon=selected['seconds'])


def cashout_display(plan, opened=False):
    if plan is None:
        st.caption('Cash-out estimate unavailable — insufficient fresh, executable-size quotes / forecast history.'); return
    st.metric('Estimated cash-out target (bid %)',f"{plan['target']:.1%}")
    st.caption(f"Illustrative cash-out range: {plan['lower']:.1%}–{plan['upper']:.1%} · horizon {plan['horizon']} sec · projected net {plan['net']*100:+.1f} percentage points after assumed fees")
    if opened: st.caption(f"Downside / trailing review level: {plan['review']:.1%} (not a guaranteed stop fill)")
    if 'review' in plan['status'].lower() or plan['status'].startswith('No positive'): st.warning(plan['status'])
    else: st.caption(plan['status'])
    st.caption('Dynamic experimental projection, not a fixed profit target or calibrated forecast. No automatic orders.')


def scalp_radar_display(row,n,bias,now,shares,fee,low,high,pre=False):
    if not row: return
    market,books,hist=row
    st.markdown('**Next round · Dynamic Cash-Out Intelligence**' if pre else '**Current round · Dynamic Cash-Out Intelligence**')
    st.caption('Experimental quote-based projections from observed midpoint movement; not calibrated probabilities. No automatic orders.')
    for side,b in books.items():
        if not 0<=now-b['ts']<=15: continue
        st.write(f"{side.upper()} · current bid {b['bid']:.1%} / entry ask {b['ask']:.1%}")
        f=scalp_projection(hist,b,n,side,bias,now,market['end'],shares,fee,low,high,pre)
        if not f:
            st.caption('Awaiting sufficient fresh quote history / trend data.'); continue
        st.write(f['status'])
        if f['entry_low']<=f['entry_high']:
            st.caption(f"Experimental entry observation range: {f['entry_low']:.1%}–{f['entry_high']:.1%}")
        else: st.caption('No entry range after estimated costs and observation limits.')
        plan=cashout_plan(f,b,bias,now,market['end'],fee,shares=shares,pre=pre)
        cashout_display(stable_target(plan,b,bias,now,market['end'],('compact',market['slug'],side,pre,shares,fee,low,high),b['ask'],fee))
        st.caption('Projected exit bids (from now, not from opening):')
        st.dataframe(pd.DataFrame([{'Horizon':f"{v['seconds']} sec",'Projected bid':f"{v['bid']:.1%}",'Illustrative range':f"{v['lower']:.1%}–{v['upper']:.1%}"} for v in f['projections']]),hide_index=True,use_container_width=True)
        st.caption(f"Observed midpoint move: {f['change']*100:+.1f} percentage points · estimated net change at selected horizon: {f['net']*100:+.1f} points after assumed fee.")


def compact_cashout(row,n,bias,now,shares,fee,low,high,pre=False):
    from html import escape
    cells=[]
    books=row[1] if row else {}
    for side in ('up','down'):
        b=books.get(side); f=plan=None
        fresh=bool(b and 0<=now-b['ts']<=15)
        if fresh:
            f=scalp_projection(row[2],b,n,side,bias,now,row[0]['end'],shares,fee,low,high,pre)
            plan=cashout_plan(f,b,bias,now,row[0]['end'],fee,shares=shares,pre=pre)
            plan=stable_target(plan,b,bias,now,row[0]['end'],('compact',row[0]['slug'],side,pre,shares,fee,low,high),b['ask'],fee)
        bid=f"{b['bid']:.1%}" if fresh else '—'
        ask=f"{b['ask']:.1%}" if fresh else '—'
        target=f"{plan['target']:.1%}" if plan else '—'
        band=f"{plan['lower']:.1%}–{plan['upper']:.1%}" if plan else '—'
        entry=f"{f['entry_low']:.1%}–{f['entry_high']:.1%}" if f and f['entry_low']<=f['entry_high'] else '—'
        status=f['status'] if f else 'Waiting for fresh quotes / history'
        review=(plan['status']+' · '+plan.get('memory','')) if plan else 'Cash-out estimate unavailable'
        cells.append(f"""<div style="min-width:0;border:1px solid rgba(128,128,128,.35);border-radius:12px;padding:10px;box-sizing:border-box;height:245px;overflow:hidden;font-variant-numeric:tabular-nums">
        <div style="font-weight:700">{side.upper()}</div><div style="font-size:12px;opacity:.8">Bid / ask</div><div style="font-size:17px;font-weight:600">{bid} / {ask}</div>
        <div style="font-size:12px;opacity:.8;margin-top:7px">Est. cash-out bid</div><div style="font-size:27px;font-weight:700">{target}</div>
        <div style="font-size:12px">Range: {band}</div><div style="font-size:12px">Entry range: {entry}</div>
        <div style="font-size:11px;line-height:14px;margin-top:7px;min-height:42px;max-height:42px;overflow:hidden" title="{escape(status+' · '+review,quote=True)}">{escape(status)}<br>{escape(review)}</div></div>""")
    st.markdown('<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px">'+''.join(cells)+'</div>',unsafe_allow_html=True)


PRICE_HORIZONS58={5:(3,5,7,10,15,20,30,45),15:(45,60,90,120,180),60:(120,180,240,300,450,600)}

def price_features58(row,n,now,settle=None):
    market,books,hist=row
    recent=[x for x in hist if 0<=now-x[0]<={5:30,15:180,60:600}[n]]
    if len(recent)<8 or recent[-1][0]-recent[0][0]<(7 if n==5 else 15) or now-recent[-1][0]>3 or any(y[0]-x[0]>12 for x,y in zip(recent,recent[1:])): return None
    b=books['up']; d=books['down']
    if any(not 0<=now-q['ts']<=3 or q['ask']-q['bid']>.08 for q in (b,d)): return None
    if abs(b['ts']-d['ts'])>2: return None
    mids=np.array([x[2] for x in recent]); times=np.array([x[0] for x in recent]); dt=np.diff(times)
    if np.any(dt<=0): return None
    p=float(mids[-1]); short=mids[times>=times[-1]-15]; long=mids[times>=times[-1]-60]
    if len(short)<3 or len(long)<4: return None
    velocity=float((short[-1]-short[0])/max(1,times[-1]-times[times>=times[-1]-15][0])); slow=float((long[-1]-long[0])/max(1,times[-1]-times[times>=times[-1]-60][0]))
    vol=float(np.sqrt(np.mean(np.diff(mids)**2/dt))); pressure=float((b['bs']-b['az'])/max(1e-9,b['bs']+b['az']))
    streaming=all(q.get('source')=='WebSocket' for q in (b,d))
    def speed(seconds):
        mask=times>=times[-1]-seconds; tt=times[mask]; mm=mids[mask]
        return float((mm[-1]-mm[0])/(tt[-1]-tt[0])) if len(tt)>=3 and tt[-1]-tt[0]>=seconds*.65 else None
    micro=speed(3) if streaming else None; mid_speed=speed(7) if streaming else None
    if n==5:
        # Only fast horizons require dense synchronized streaming observations.
        fast=streaming and micro is not None and mid_speed is not None and all(now-q['ts']<=2 for q in (b,d)) and abs(b['ts']-d['ts'])<=1.5 and now-times[-1]<=2 and np.max(dt[times[1:]>=times[-1]-7])<=2.5
        if not fast: streaming=False; micro=None; mid_speed=None
    depth=(b.get('depth',0)-d.get('depth',0))/2 if streaming else 0.
    flow=(b.get('flow',0)-d.get('flow',0))/2 if streaming else 0.
    broad=None; medium=None
    if n!=5:
        lookback={15:120,60:300}[n]; minimum={15:45,60:120}[n]
        mask=times>=times[-1]-lookback; tt=times[mask]; mm=mids[mask]
        if len(tt)<8 or tt[-1]-tt[0]<minimum: return None
        # Time buckets avoid overweighting bursts of quote messages.
        buckets={}
        for t,v in zip(tt,mm): buckets[int(t//5)]=(t,v)
        arr=np.asarray(list(buckets.values())); tx=arr[:,0]-arr[0,0]; yy=arr[:,1]
        broad=float(np.polyfit(tx,yy,1)[0])
        medium=slow
    rem=market['end']-now; s=float(settle['p']) if settle else p
    return dict(broad=broad,medium=medium,micro=micro,mid_speed=mid_speed,depth=depth,flow=flow,streaming=streaming,p=p,down=float(recent[-1][3]),velocity=velocity,slow=slow,vol=vol,pressure=pressure,settle=s,verified=settle is not None,remaining=rem,stamp=float(times[-1]),feature=[p,velocity*30,slow*60,vol*math.sqrt(30),pressure,s,rem/(60*n)])

def price_prediction58(f,h,records,n):
    # Separate point and path-extrema estimates; no entry bands, fees or cash-out targets.
    p=f['p']; drift=(.65*f['velocity']+.35*f['slow'])*min(h,45)+.12*(f['settle']-p)*min(1,h/60)+.012*f['pressure']*min(1,h/30)
    if n!=5 and f.get('broad') is not None:
        long_weight={15:.78,60:.90}[n]
        effective={15:90,60:240}[n]
        slope=long_weight*f['broad']+(1-long_weight)*f['slow']
        drift=slope*effective*(1-math.exp(-h/effective))+.12*(f['settle']-p)*min(1,h/60)
    center=float(np.clip(p+drift,.01,.99)); width=max(.005,f['vol']*math.sqrt(h)*.8)
    low=float(np.clip(min(p,center)-width,.01,.99)); high=float(np.clip(max(p,center)+width,.01,.99))
    # Only completed, previously observed trials; compare like markets and horizons.
    candidates=[r for r in records if r['n']==n and r['h']==h and r.get('actual') is not None and r['due']<f['stamp'] and r['verified']==f['verified']]
    if len(candidates)>=30 and len({r['slug'] for r in candidates})>=3:
        scale=np.array([.18,.12,.15,.06,.7,.25,.35]); x=np.array(f['feature']); dist=np.array([np.linalg.norm((np.array(r['feature'])-x)/scale) for r in candidates]); idx=np.argsort(dist)[:25]
        if dist[idx[-1]]<=3:
            w=1/(.25+dist[idx]); w=w/w.sum(); analog=[candidates[i] for i in idx]
            center,low,high=[float(np.clip(p+np.dot(w,[r[k]-r['p'] for r in analog]),.01,.99)) for k in ('actual','actual_low','actual_high')]
            low=min(low,center,p); high=max(high,center,p)
            return center,low,high,'Historical analog · 25 samples'
    return center,low,high,'Heuristic · uncalibrated'

def countdown_windows592(batch):
    """Coarse windows for modeled cumulative extrema, not calibrated arrival times."""
    if not batch or not batch.get('visual'): return {}
    rows=sorted(batch['visual'],key=lambda r:r['due'])
    start=float(batch['f']['stamp']); end=float(batch['end'])
    def window(key,choose):
        target=choose(r[key] for r in rows)
        # Cumulative extrema may occur anywhere before the first horizon predicting them.
        first=next(r for r in rows if abs(r[key]-target)<1e-9)
        return (max(0,int(math.ceil(end-start))),max(0,int(math.floor(end-first['due']))))
    lo=window('low',min); hi=window('high',max)
    return {'UP':(lo,hi),'DOWN':(hi,lo)}


def countdown_label592(window):
    if window is None: return 'Unavailable'
    def fmt(s): return f'{s//60}:{s%60:02d}'
    return f'{fmt(window[0])}–{fmt(window[1])} left'


def countdown_status592(window,end,now,invalid=False):
    if window is None: return 'Unavailable'
    if invalid: return 'Conditions changed'
    left=end-now
    if left>window[0]: return 'Approaching'
    if left>=window[1] and left>0: return 'Window active'
    return 'Window ended'


MIN_TREND_MOVE = 0.10  # absolute probability movement: 10 percentage points
MIN_TREND_SECONDS = 3.0  # default for five-minute batches
TREND_MINUTES_SECONDS={5:3,15:45,60:120}

def trend_duration(n): return TREND_MINUTES_SECONDS[n]

def structural_gate(state,n,slug,f,candidate):
    """Confirm broad direction on fresh distinct observations; no forced actionable forecast."""
    if n==5: return candidate,'Micro-trend mode'
    if state.get('slug')!=slug:
        state.clear(); state.update(slug=slug,primary=None,pending=None,since=None,last=None)
    if f is None:
        state.update(pending=None,since=None,last=None)
        return None,'Stale / warming up — no active forecast'
    stamp=f['stamp']; broad=f.get('broad'); slow=f['slow']
    threshold={15:.00018,60:.000075}[n]; confirm={15:12,60:30}[n]
    if state.get('last') is not None and stamp-state['last']>12:
        state.update(pending=None,since=None)
    if state.get('last') is None or stamp>state['last']:
        state['last']=stamp
        evidence=('UP' if broad>=threshold and slow>=0 else 'DOWN' if broad<=-threshold and slow<=0 else None) if broad is not None else None
        if evidence is None or evidence==state['primary']:
            state.update(pending=None,since=None)
        elif evidence!=state.get('pending'):
            state.update(pending=evidence,since=stamp)
        elif stamp-state['since']>=confirm:
            state.update(primary=evidence,pending=None,since=None)
    primary=state['primary']
    if primary is None: return None,'Establishing broader trend'
    sign=1 if primary=='UP' else -1
    if broad is None or sign*broad<threshold:
        return None,primary+' · weakening / reversal not confirmed'
    if sign*slow<0:
        return None,primary+' · temporary pullback / forecast paused'
    legs=trend_legs60(candidate)
    if not legs or any(r['side']!=primary for r in legs):
        return None,primary+' · no qualifying aligned forecast'
    return candidate,primary+' · established broader trend'


def trend_legs60(batch):
    """Ordered material endpoint moves, not cumulative uncertainty extrema."""
    if not batch or not batch.get('visual'): return []
    f=batch['f']; origin=float(f['stamp']); end=float(batch['end'])
    points=[(origin,float(f['p']))]+[(float(r['due']),float(r['pred'])) for r in sorted(batch['visual'],key=lambda r:r['due']) if origin<r['due']<end]
    # Merge small wiggles; a reversal needs at least 3 percentage points.
    pivots=[0]; direction=0; extreme=0
    for i in range(1,len(points)):
        delta=points[i][1]-points[extreme][1]
        if direction==0:
            if abs(delta)>=.03: direction=1 if delta>0 else -1; extreme=i
        elif direction*delta>0: extreme=i
        elif direction*delta<=-.03:
            pivots.append(extreme); direction=-direction; extreme=i
    if extreme>pivots[-1]: pivots.append(extreme)
    def window(i):
        # Adjacent endpoint midpoints delimit a coarse observation bin.
        t=points[i][0]; a=(points[i-1][0]+t)/2 if i else t
        b=(t+points[i+1][0])/2 if i+1<len(points) else t
        return (max(0,int(math.ceil(end-a))),max(0,int(math.floor(end-b))))
    legs=[]
    for a,b in zip(pivots,pivots[1:]):
        t,p=points[a]; u,q=points[b]; side='UP' if q>p else 'DOWN'
        entry=p if side=='UP' else 1-p; exit=q if side=='UP' else 1-q
        # Midpoint forecasts are not executable ask/bid estimates.
        if exit-entry >= MIN_TREND_MOVE - 1e-9 and u-t >= trend_duration(batch.get('n',5)):
            legs.append(dict(side=side,entry=entry,exit=exit,entry_window=window(a),exit_window=window(b),start=t,finish=u))
    return legs


def trend_cards60(batch,now,invalid=False):
    from html import escape
    legs=trend_legs60(batch); cards=[]
    duration=trend_duration((batch or {}).get('n',5))
    if not legs:
        st.caption(f'No projected trend meeting both 10 percentage points and {duration} seconds · scanning continues.')
    for i in range(len(legs)):
        r=legs[i]; color='#16a34a' if r['side']=='UP' else '#dc2626'
        status=countdown_status592(r['entry_window'],batch['end'],now,invalid)
        peakstatus=countdown_status592(r['exit_window'],batch['end'],now,invalid)
        cards.append(f'''<div style="border:1px solid rgba(128,128,128,.35);border-radius:12px;padding:12px;min-height:190px;box-sizing:border-box;font-variant-numeric:tabular-nums"><strong>Predicted trend #{i+1} · <span style="color:{color}">{r['side']}</span></strong><div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:8px"><div><small>Paper entry midpoint</small><div style="font-size:30px;font-weight:700">{r['entry']:.1%}</div><small>Entry · countdown</small><div style="font-weight:650">{countdown_label592(r['entry_window'])}</div><small>{escape(status)}</small></div><div><small>Paper cash-out midpoint</small><div style="font-size:30px;font-weight:700">{r['exit']:.1%}</div><small>Peak · countdown</small><div style="font-weight:650">{countdown_label592(r['exit_window'])}</div><small>{escape(peakstatus)}</small></div></div><div style="margin-top:8px;font-size:13px">Projected move +{(r['exit']-r['entry'])*100:.1f} pp · modeled duration {r['finish']-r['start']:.0f}s</div></div>''')
    st.html('<div style="display:grid;gap:8px">'+''.join(cards)+'</div>')
    if batch and batch.get('visual'):
        factors=[r['cal_factor'] for r in batch['visual'] if 'cal_factor' in r]
        if factors: st.caption(f'Movement calibration: {min(factors):.0%}–{max(factors):.0%} of raw projected change · experimental shrinkage, not confidence.')
    st.caption(f'Minimum modeled duration {duration}s; endpoint separation does not establish continuous movement or a {duration}s price hold. Ordered endpoint scenarios, not trained turning-point times. Countdown bins are coarse; midpoint levels exclude spreads and fees. Paper observation only.')


def safe_chart_observations(history, origin, horizon, side, live_now=None):
    """Read only complete, finite, in-range quotes; never infer missing DOWN quotes."""
    ix = 2 if side == 'up' else 3
    points = {}
    for v in history if history is not None else ():
        try:
            if not isinstance(v, (tuple, list, np.ndarray)) or len(v) <= ix:
                continue
            t, value = float(v[0]), float(v[ix])
            if not math.isfinite(t) or not math.isfinite(value) or not 0 <= value <= 1:
                continue
            if 0 <= t-origin <= horizon and (live_now is None or t <= live_now):
                points[t-origin] = value
        except (TypeError, ValueError, IndexError, OverflowError):
            continue
    return sorted(points.items())


def lifecycle_path(batch, now, invalid=False):
    """Read-only endpoint interpretation; never manufactures a reversal or confidence."""
    if invalid or not batch or not batch.get('visual'): return []
    origin=float(batch['f']['stamp']); end=float(batch['end']); n=batch['n']
    points=[(origin,float(batch['f']['p']))]
    for r in sorted(batch['visual'],key=lambda r:r['due']):
        t,p=float(r['due']),float(r['pred'])
        if points[-1][0]<t<end and math.isfinite(p) and 0<=p<=1: points.append((t,p))
    if len(points)<2 or now>=points[-1][0]: return []
    def window(i):
        return (max(0,int(math.ceil(end-points[max(0,i-1)][0]))),max(0,int(math.floor(end-points[i][0]))))
    pivots=[0]; extreme=0; direction=0
    for i in range(1,len(points)):
        delta=points[i][1]-points[extreme][1]
        if not direction:
            if abs(delta)>=.03: direction=1 if delta>0 else -1; extreme=i
        elif direction*delta>0: extreme=i
        elif direction*delta<=-.03:
            pivots.append(extreme); direction=-direction; extreme=i
    if extreme>pivots[-1]: pivots.append(extreme)
    result=[]
    for a,b in zip(pivots,pivots[1:]):
        t,p=points[a]; u,q=points[b]; sign=1 if q>p else -1
        if u-t<trend_duration(n) or abs(q-p)<MIN_TREND_MOVE-1e-9 or u<=now: continue
        first=next(i for i in range(a+1,b+1) if sign*(points[i][1]-p)>=MIN_TREND_MOVE-1e-9)
        targets=[dict(price=points[first][1] if sign>0 else 1-points[first][1],window=window(first),due=points[first][0])]
        if b!=first and sign*(q-points[first][1])>=.03-1e-9:
            targets.append(dict(price=q if sign>0 else 1-q,window=window(b),due=u))
        result.append(dict(side='UP' if sign>0 else 'DOWN',start=t,finish=u,base=p if sign>0 else 1-p,formation=window(a+1),targets=targets,peak=window(b),boundary=b==len(points)-1))
    return result


def lifecycle_panel(batch,now,invalid=False):
    with st.expander('Experimental · trend timing and extension',expanded=True):
        legs=lifecycle_path(batch,now,invalid)
        if not legs:
            st.caption('No fresh qualifying lifecycle forecast. No reversal inferred.'); return
        for i,leg in enumerate(legs):
            st.markdown(f"**{leg['side']} contract · modeled phase {i+1}**")
            st.caption(f"Anchor midpoint {leg['base']:.1%} · first modeled movement interval {countdown_label592(leg['formation'])}")
            for j,target in enumerate(leg['targets']):
                label='Primary threshold' if j==0 else 'Extended target'
                status='elapsed' if now>=target['due'] else 'projected'
                st.write(f"{label}: {target['price']:.1%} · {countdown_label592(target['window'])} ({status})")
            st.caption(('Horizon endpoint (not a confirmed peak): ' if leg['boundary'] else 'Modeled local extreme: ')+countdown_label592(leg['peak']))
            if i+1<len(legs) and legs[i+1]['side']!=leg['side'] and legs[i+1]['start']==leg['finish']:
                st.caption('Modeled opposite phase: '+legs[i+1]['side']+' · '+countdown_label592(legs[i+1]['formation']))
            else: st.caption('Reversal timing: insufficient modeled evidence')
        st.caption('Experimental interpretation of existing forecast endpoints, not independent timing predictions or calibrated probabilities. Windows are checkpoint intervals, not guaranteed first-hit times. DOWN uses the modeled complement. Paper research only.')


def price_visual581(f=None, forecasts=(), now=0, n=15, message='Waiting for fresh quotes.', origin_label='Published', batch=None, live_now=None, invalid=False, observed_history=()):
    # Fixed-size, server-rendered SVG; no browser scripts or additional dependencies.
    from html import escape
    w,h=420,220; left,right,top,bottom=43,405,12,190
    horizon=max([*PRICE_HORIZONS58[n], *[r['h'] for r in forecasts]]); x=lambda t:left+(right-left)*max(0,min(1,t/horizon))
    y=lambda p:bottom-(bottom-top)*max(0,min(1,p))
    parts=[f'<svg role="img" aria-label="Independent UP and DOWN midpoint forecasts" viewBox="0 0 {w} {h}" style="width:100%;height:230px;display:block" xmlns="http://www.w3.org/2000/svg">']
    for pct in (0,20,40,60,80,100):
        yy=y(pct/100); parts.append(f'<path d="M{left} {yy}H{right}" stroke="currentColor" opacity=".14"/><text x="{left-5}" y="{yy+4}" fill="currentColor" text-anchor="end" font-size="11">{pct}%</text>')
    parts.append(f'<text x="{left}" y="210" fill="currentColor" font-size="11">{escape(origin_label)}</text>')
    for t in sorted(set(PRICE_HORIZONS58[n]) | {r['h'] for r in forecasts}):
        if t<horizon/4: continue
        label=f'{t//60}m' if t%60==0 else f'{t}s'
        parts.append(f'<text x="{x(t)}" y="210" fill="currentColor" text-anchor="{"end" if t==horizon else "middle"}" font-size="11">{label}</text>')
    valid=sorted(forecasts,key=lambda r:r['due'])
    for side,color in [('up','#16a34a'),('down','#dc2626')]:
        if f is None: continue
        pts=[(0,f['p'] if side=='up' else f['down'])]+[(r['due']-now,r['pred'] if side=='up' else 1-r['pred']) for r in valid]
        coords=' '.join(f'{x(t):.2f},{y(v):.2f}' for t,v in pts)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="5 4"/>')
        observed = safe_chart_observations(observed_history, now, horizon, side, live_now)
        if len(observed) > 1:
            observed_coords = ' '.join(f'{x(t):.2f},{y(v):.2f}' for t,v in observed)
            parts.append(f'<polyline points="{observed_coords}" fill="none" stroke="{color}" stroke-width="2" opacity=".8"><title>Observed {side.upper()} midpoint</title></polyline>')
        elif observed:
            t,v = observed[0]
            parts.append(f'<circle cx="{x(t):.2f}" cy="{y(v):.2f}" r="2" fill="{color}"><title>Observed {side.upper()} midpoint</title></circle>')
        for t,v in pts:
            parts.append(f'<circle cx="{x(t):.2f}" cy="{y(v):.2f}" r="4" fill="{color}"><title>{v:.1%} · {t:.0f}s</title></circle>')
    if not valid: parts.append(f'<text x="224" y="100" text-anchor="middle" fill="currentColor" font-size="12">{escape(message)}</text>')
    parts.append('</svg>')
    trend_cards60(batch if batch else {'n':n},live_now if live_now is not None else now,invalid)
    cross_summary59(batch)
    lifecycle_panel(batch, live_now if live_now is not None else now, invalid)
    st.html(''.join(parts))
    st.caption('Locked forecast from publication time. Dashed lines connect estimated endpoints; solid lines show available observed midpoints. Missing samples are skipped. Highs/lows are estimated extrema, not executable quotes.')

# Event-driven publication; spacing is a noise filter, not a round quota.
PRICE_SPACING582={5:1,15:10,60:25}
PRICE_PRELEAD583={5:(60,10),15:(120,15),60:(300,30)}

def microburst_target(f,h,center):
    """Experimental movement envelope, not a statistical confidence interval."""
    p=f['p']; h=max(0.,float(h))
    slope=max(abs(f.get('velocity',0)),abs(f.get('slow',0)),abs(f.get('micro') or 0),abs(f.get('mid_speed') or 0))
    budget=min(.35,max(.04,2.5*max(0.,f.get('vol',0))*math.sqrt(h)+slope*8*(1-math.exp(-h/8))))
    return max(.01,min(.99,p+max(-budget,min(budget,center-p))))


def microburst_gate(state,slug,f,candidate):
    """First direction is immediate; an opposite forecast needs fresh sustained evidence."""
    if slug is not None and state.get('slug')!=slug:
        state.clear(); state.update(slug=slug,primary=None,pending=None,since=None,last=None)
    legs=trend_legs60(candidate)
    if f is None or not legs:
        state.update(pending=None,since=None,last=None)
        return None,'No supported trend — forecast withdrawn'
    stamp=f['stamp']; side=legs[0]['side']; last=state.get('last')
    if last is not None and stamp<=last:
        return (candidate,'Direction unchanged') if side==state.get('primary') else (None,'Waiting for fresh reversal evidence')
    if last is not None and stamp-last>2.5: state.update(pending=None,since=None)
    state['last']=stamp
    if state.get('primary') is None or side==state['primary']:
        state.update(primary=side,pending=None,since=None)
        return candidate,'Direction supported'
    sign=1 if side=='UP' else -1
    momentum=f.get('micro') if f.get('micro') is not None else f.get('velocity',0)
    if sign*momentum<=0:
        state.update(pending=None,since=None)
        return None,'Opposite projection lacks observed momentum'
    if state.get('pending')!=side:
        state.update(pending=side,since=stamp)
    elif stamp-state['since']>=3:
        state.update(primary=side,pending=None,since=None)
        return candidate,'Reversal confirmed (experimental)'
    return None,'Original forecast withdrawn — reversal confirmation pending'


def microburst_withdraw(batch,now,status):
    return dict(batch,visual=[],created=now,count=batch['count']+1,withdrawal=status)


def microburst_track(log,row,now):
    """Score published first-leg midpoint target; retain invalidation separately."""
    for b in log:
        trial=b.get('published_target')
        if not trial or trial.get('result')!='Pending': continue
        if row and row[0].get('slug')==b.get('slug'):
            for x in row[2]:
                if trial['last']<x[0]<=trial['due']:
                    if x[0]-trial['last']>2.5: trial['gap']=True
                    trial['last']=x[0]
                    price=x[2] if trial['side']=='UP' else 1-x[2]
                    if price>=trial['target']-1e-9:
                        trial['result']='Target observed'; break
        if trial['result']=='Pending' and now>=trial['due']:
            trial['result']='Unverified (missing samples)' if trial['gap'] or trial['due']-trial['last']>2.5 else 'Target not observed'


def microburst_register(batch):
    legs=trend_legs60(batch)
    if legs:
        r=legs[0]; batch['published_target']=dict(side=r['side'],target=r['exit'],due=r['finish'],last=batch['f']['stamp'],gap=False,result='Pending')


def forecast_changed602(old,new,n,now):
    legs=trend_legs60(new)
    if old is None: return bool(legs)
    if new['quote_stamp']<=old.get('quote_stamp',old['created']): return False
    prior=trend_legs60(old)
    if not legs: return bool(prior)  # immediately withdraw sub-threshold forecasts
    if now-old['created']<PRICE_SPACING582[n]: return False
    if not prior or old.get('pre')!=new.get('pre'): return True
    if now>=max(r['due'] for r in old['visual']): return True
    if [r['side'] for r in legs]!=[r['side'] for r in prior]: return True
    if old['f']['verified']!=new['f']['verified']: return True
    return any(abs(a['entry']-b['entry'])>=.04 or abs(a['exit']-b['exit'])>=.04 or abs(a['finish']-b['finish'])>=max(3,PRICE_SPACING582[n]*2) for a,b in zip(legs,prior))


# Shared BTC state survives contract rollover; no old contract midpoint is transferred.
def cross_context59(radar,n,now):
    weights={5:{5:.60,15:.30,60:.10},15:{5:.25,15:.55,60:.20},60:{5:.10,15:.30,60:.60}}[n]
    biases={k:radar.next_bias(k,now) for k in weights}
    main=biases[n]
    if not main or main.get('side') not in ('UP','DOWN'): return None
    sign=1 if main['side']=='UP' else -1
    available=[k for k,b in biases.items() if b and b.get('side') in ('UP','DOWN','NEUTRAL')]
    agreement=sum(weights[k]*(1 if biases[k]['side']==main['side'] else -1 if biases[k]['side']!='NEUTRAL' else 0) for k in available)
    fast,short,primary,broad=TREND_WINDOWS[n][:4]
    a=sign*main['fast']/fast; b=sign*(main['short']-main['fast'])/max(1,short-fast)
    opposing=bool(main.get('pending') or main.get('health') in ('Weakening','Exhausted','Invalidated') or (a<0 and b>0))
    extra=radar.feed.extras(); flow=extra.get('pressure_ratio_30')
    if flow is not None and math.isfinite(flow) and sign*flow<-.25: opposing=True
    age=max(0,float(main.get('duration',0)))
    with radar.lock: episodes=list(getattr(radar,"trend_episodes59",{}).get(n,()))
    comparable=[duration-age for direction,duration in episodes if direction==main['side'] and duration>=age]
    duration_band=tuple(float(x) for x in np.quantile(comparable,[.25,.75])) if len(comparable)>=15 else None
    stage='Exhaustion warning' if opposing else 'Formation' if age<short else 'Acceleration' if a>max(.01,b*1.5) else 'Continuation'
    # Decaying directional impulse; opposing momentum is a warning, not a confirmed reversal.
    strength=max(0,min(1,agreement))*max(.15,min(1,abs(main['score'])))
    life=max(fast,min(primary,primary*.7-age*.25))
    return dict(side=main['side'],sign=sign,stage=stage,age=age,agreement=agreement,strength=strength,life=life,opposing=opposing,stamp=now,duration_band=duration_band,duration_n=len(comparable))

def cross_prediction59(f,h,records,n,ctx,lead=0):
    center,low,high,method=price_prediction58(f,h,records,n)
    if not ctx: return center,low,high,method
    # Bounded logit adjustment, decays as the inherited trend ages. No certainty claim.
    t=max(0,lead); life=ctx['life']; strength=ctx['strength']; sign=ctx['sign']
    impulse=(1-math.exp(-h/max(1,life)))*math.exp(-t/max(1,life))*math.exp(-h/max(1,life*3))
    shift=sign*strength*impulse*(.65 if not ctx['opposing'] else -.25)
    def adjust(p):
        p=max(.01,min(.99,p)); return 1/(1+math.exp(-(math.log(p/(1-p))+shift)))
    c=adjust(center); lo=min(f['p'],c,adjust(low)); hi=max(f['p'],c,adjust(high))
    return c,lo,hi,method+' + shared BTC trend'

# Experimental movement shrinkage; learn only from completed, comparable rounds.
CAL_PRIOR601={5:.75,15:.65,60:.70}

def calibration601(records,n,h,origin,verified,stamp,p,raw):
    prior=CAL_PRIOR601[n]*(1 if verified else .85)
    sign=1 if raw>=p else -1
    eligible=[r for r in records if r.get('n')==n and r.get('h')==h and r.get('origin')==origin and r.get('verified')==verified and r['due']+4<stamp and r.get('raw_pred') is not None and r.get('actual') is not None and r.get('p') is not None and sign*(r['raw_pred']-r['p'])>=.03]
    rows=list({r['slug']:r for r in sorted(eligible,key=lambda r:r['due'])}.values())[-100:]
    if len(rows)<15: return prior,len(rows)
    ratios=[(r['actual']-r['p'])/(r['raw_pred']-r['p']) for r in rows]
    fitted=float(np.clip(np.median(ratios),0,1)); weight=len(rows)/(len(rows)+30)
    return (1-weight)*prior+weight*fitted,len(rows)

# V6.1: regularized endpoint learning; chronological validation by distinct market rounds.
def adaptive61(records,n,h,origin,verified,stamp,p,raw,base):
    eligible=[r for r in records if r.get('n')==n and r.get('h')==h and r.get('origin')==origin and r.get('verified')==verified and r.get('due',float('inf'))+4<stamp and all(r.get(k) is not None for k in ('p','raw_pred','actual','slug'))]
    rows=list({r['slug']:r for r in sorted(eligible,key=lambda r:r['due'])}.values())[-160:]
    if len(rows)<40: return base,len(rows),'warming up'
    def features(p,raw):
        d=raw-p
        return [1.,d,p-.5,d*abs(d)*4]
    x=np.asarray([features(r['p'],r['raw_pred']) for r in rows]); y=np.asarray([r['actual']-r['p'] for r in rows]); anchors=np.asarray([r['p'] for r in rows]); raw_values=np.asarray([r['raw_pred'] for r in rows])
    def fit(a,b): return np.linalg.solve(a.T@a+np.diag([.5,2.,2.,2.]),a.T@b)
    cut=int(len(rows)*.7); w=fit(x[:cut],y[:cut]); validation=np.clip(anchors[cut:]+x[cut:]@w,.01,.99)
    # Compare against the unchanged midpoint and the fixed prior, using untouched later rounds.
    prior=CAL_PRIOR601[n]*(1 if verified else .85)
    fixed=anchors[cut:]+prior*(raw_values[cut:]-anchors[cut:]); actual=anchors[cut:]+y[cut:]
    err=np.mean(abs(validation-actual)); benchmark=min(np.mean(abs(fixed-actual)),np.mean(abs(anchors[cut:]-actual)))
    if err>=.95*benchmark: return base,len(rows),'validation gate blocked'
    w=fit(x,y); predicted=float(np.clip(p+np.asarray(features(p,raw))@w,.01,.99))
    return float(np.clip(.5*base+.5*predicted,.01,.99)),len(rows),'validated blend'


def replay61(frame):
    # Offline midpoint-only replay. Forecast at t, resolve at t+15s, never cross rounds.
    needed={'timestamp','slug','market_minutes','up_mid'}
    if not needed.issubset(frame.columns): raise ValueError('CSV needs timestamp (Unix seconds), slug, market_minutes, up_mid (0–1).')
    frame=frame[list(needed)].copy()
    for k in ('timestamp','market_minutes','up_mid'): frame[k]=pd.to_numeric(frame[k],errors='raise')
    if not np.isfinite(frame[['timestamp','market_minutes','up_mid']]).all().all() or not frame.up_mid.between(0,1).all() or not frame.market_minutes.isin([5,15,60]).all(): raise ValueError('Invalid timestamps, prices or market durations.')
    records=[]
    for (n,slug),g in frame.groupby(['market_minutes','slug']):
        g=g.sort_values('timestamp').drop_duplicates('timestamp'); t=g.timestamp.to_numpy(); p=g.up_mid.to_numpy()
        # One non-overlapping 15s forecast every 20s, requiring observed 5s history.
        last=-float('inf')
        for i in range(len(t)):
            if t[i]-last<20: continue
            j=np.searchsorted(t,t[i]-5,side='right')-1; k=np.searchsorted(t,t[i]+15)
            if j<0 or k>=len(t) or t[i]-t[j]>6 or t[k]-t[i]>16 or np.max(np.diff(t[j:k+1]))>2: continue
            raw=float(np.clip(p[i]+3*(p[i]-p[j]),.01,.99)); base=float(p[i]+CAL_PRIOR601[int(n)]*.85*(raw-p[i])); last=t[i]
            records.append(dict(n=int(n),h=15,origin='replay',verified=False,slug=str(slug),p=float(p[i]),raw_pred=raw,actual=float(p[k]),due=float(t[k]),created=float(t[i]),baseline_pred=base))
    records.sort(key=lambda r:r['created']); history=[]; out=[]
    for r in records:
        pred,count,status=adaptive61(history,r['n'],15,'replay',False,r['created'],r['p'],r['raw_pred'],r['baseline_pred']); history.append(r)
        out.append(dict(r,pred=pred,status=status,training_rounds=count))
    return pd.DataFrame(out)


def learning_panel61():
    with st.expander('Adaptive learning & historical replay · V6.1',expanded=False):
        st.caption('Ridge regression on completed midpoint forecasts. Separate market, horizon and current/pre-opening models. Minimum 40 distinct rounds; later-round validation must beat fixed-prior and unchanged-price baselines by 5% before blending. Session-local learning; no orders.')
        rows=st.session_state.get('price58',{}).get('done',[])+st.session_state.get('price59_pre_done',[])
        if rows:
            df=pd.DataFrame(rows); st.download_button('Export completed forecast observations',df.drop(columns=['samples'],errors='ignore').to_csv(index=False),'forecast_observations.csv','text/csv')
        st.caption('Historical replay uses a simplified 5s momentum proxy and 15s endpoint, not the full live model. Upload real tick data; no dataset is bundled. Midpoint accuracy is not executable profit.')
        upload=st.file_uploader('Historical tick CSV',type=['csv'],key='replay61_csv')
        if upload is not None and st.button('Run chronological replay',key='replay61_run'):
            try: st.session_state['replay61_result']=replay61(pd.read_csv(upload))
            except Exception as e: st.error(str(e))
        result=st.session_state.get('replay61_result')
        if result is not None:
            if result.empty: st.warning('No valid contiguous tick windows.')
            else:
                q=result.copy(); q['Adaptive MAE (pp)']=100*abs(q.pred-q.actual); q['Fixed MAE (pp)']=100*abs(q.baseline_pred-q.actual); q['Unchanged MAE (pp)']=100*abs(q.p-q.actual)
                st.dataframe(q.groupby(['n','status'])[['Adaptive MAE (pp)','Fixed MAE (pp)','Unchanged MAE (pp)']].agg(['count','mean']),use_container_width=True)
                st.download_button('Export replay results',q.to_csv(index=False),'replay_results.csv','text/csv')


def calibrated_prediction601(f,h,records,n,ctx,lead=0,origin='current',learn_stamp=None):
    if n==5: records=[r for r in records if r.get('model_revision')=='microburst3']
    raw,lo,hi,method=cross_prediction59(f,h,records if origin=='current' else [],n,ctx,lead)
    p=f['p']; stamp=f['stamp'] if learn_stamp is None else learn_stamp
    if n==5 and f.get('micro') is not None and f.get('mid_speed') is not None:
        # Bounded, decaying microburst impulse; opposing fast momentum reduces continuation.
        m=f['micro']; v=f['mid_speed']; acceleration=m-v
        depth=f.get('depth',0); flow=f.get('flow',0)
        decay=math.exp(-max(0,lead)/5) if origin=='pre' else 1.
        slope=.75*m+.25*v+.20*acceleration
        exhaustion=(m*v<0 or (abs(m)<.4*abs(v)))
        impulse=slope*6*(1-math.exp(-h/6))+.04*(.55*depth+.45*flow)*(1-math.exp(-h/4))
        if exhaustion: impulse*=.35
        blend=.80*math.exp(-max(0,h-10)/20)*decay
        raw=float(np.clip((1-blend)*raw+blend*(p+float(np.clip(impulse,-.30,.30))),.01,.99))
        method+=' + experimental microburst'
    elif f.get('micro') is not None and f.get('mid_speed') is not None:
        # Experimental short-lived pressure impulse; decay before next-round opening.
        m=f['micro']; v=f['mid_speed']; depth=f.get('depth',0); flow=f.get('flow',0)
        decay=math.exp(-max(0,lead)/8) if origin=='pre' else 1.
        impulse=(.65*m+.35*v)*8*(1-math.exp(-h/8))+.035*(.6*depth+.4*flow)*(1-math.exp(-h/5))
        blend={5:.65,15:.15,60:.05}[n]*math.exp(-max(0,h-10)/35)*decay
        raw=float(np.clip((1-blend)*raw+blend*(p+float(np.clip(impulse,-.30,.30))),.01,.99))
        method+=' + micro/order flow' 
    k,count=calibration601(records,n,h,origin,f['verified'],stamp,p,raw)
    center=float(np.clip(p+k*(raw-p),.01,.99))
    center,learn_n,status=adaptive61(records,n,h,origin,f['verified'],stamp,p,raw,center)
    if n==5:
        center=microburst_target(f,h,center)
        method+=' + movement envelope'
    return center,min(lo,p,center),max(hi,p,center),method+f' · shrink {k:.0%} ({count} rounds) · ML {status} ({learn_n})',raw,k,count

def cross_summary59(batch):
    c=(batch or {}).get('ctx'); v=(batch or {}).get('visual',[])
    moves=[('Rise' if r['side']=='UP' else 'Dip',r['finish']-batch['f']['stamp'],r['exit'] if r['side']=='UP' else 1-r['exit']) for r in trend_legs60(batch)]
    band=c.get('duration_band') if c else None
    duration=(f"{band[0]:.0f}–{band[1]:.0f}s remaining (historical middle 50%)" if band else f"Collecting observations ({c.get('duration_n',0)}/15)" if c else 'Collecting observations')
    lines=[('Underlying trend', {'UP':'Bullish','DOWN':'Bearish'}.get(c['side'],'Unconfirmed') if c else 'Unconfirmed'),('Trend stage',c['stage'] if c else 'Unavailable'),('Exhaustion warning',('Elevated' if c['opposing'] else 'Not detected') if c else 'Unavailable'),('Projected sequence',' → '.join(x[0] for x in moves[:3]) if moves else 'No material move projected'),('Trend duration history',duration),('Projected endpoint timing',' · '.join(f'{d} {p:.0%} by +{h:.0f}s' for d,h,p in moves[:3]) if moves else 'Unavailable')]
    from html import escape
    items=''.join(f'<div style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.2fr);gap:8px;padding:5px 0;border-bottom:1px solid rgba(128,128,128,.12);font-size:14px"><span>{escape(k)}</span><strong style="text-align:right;overflow-wrap:anywhere">{escape(val)}</strong></div>' for k,val in lines)
    st.html('<div style="margin:8px 0;padding:8px;border:1px solid rgba(128,128,128,.25);border-radius:10px">'+items+'</div>')
    st.caption('Trend snapshot at publication. Endpoint timing is not an exact turning time; duration history is descriptive, not a guaranteed forecast.')

def strategic_preview(candidate, row, extra, now, n):
    """Shadow research: distinguish future modeled onset from target lead."""
    if not candidate or not row or not candidate.get('f', {}).get('streaming'): return None
    books=row[1]; window={5:5,15:15,60:30}[n]
    btc=extra.get('pressure_ratio_'+str(window)); count=extra.get('pressure_count_'+str(window),0)
    if btc is None or not math.isfinite(btc) or count<3: return None
    if any(q.get('source')!='WebSocket' or not 0<=now-q['ts']<=2 for q in books.values()): return None
    if abs(books['up']['ts']-books['down']['ts'])>1.5: return None
    for leg in trend_legs60(candidate):
        sign=1 if leg['side']=='UP' else -1
        if leg['finish']-now<10 or sign*btc<.15: continue
        b=books[leg['side'].lower()]; other=books['down' if sign==1 else 'up']
        if b.get('trade_n',0)+other.get('trade_n',0)<3: continue
        flow=(b.get('flow',0)-other.get('flow',0))/2
        if flow<.10: continue
        depth=(b.get('depth',0)-other.get('depth',0))/2
        if b['ask']-b['bid']>.05: continue
        # These scores are descriptive, not estimated probabilities.
        return dict(side=leg['side'],target=leg['exit'],anchor=leg['entry'],start=leg['start'],due=leg['finish'],published=now,slug=candidate['slug'],end=candidate['end'],btc=btc,flow=flow,depth=depth,onset_lead=leg['start']-now,target_lead=leg['finish']-now)
    return None


def strategic_panel(candidate,row,extra,now,n):
    st.markdown('**Strategic intelligence · advance watch (paper research)**')
    preview=strategic_preview(candidate,row,extra,now,n)
    if not preview:
        st.caption('No fresh qualifying advance watch. Requires executed flow on both markets and a modeled target at least 10s ahead.')
        return
    r=preview
    st.write(f"{r['side']} · modeled {r['anchor']:.1%} → {r['target']:.1%} · target in {r['target_lead']:.0f}s")
    st.caption(f"Modeled target countdown: {countdown_label592((max(0,int(r['end']-r['due'])),max(0,int(r['end']-r['due']))))} · BTC executed imbalance {r['btc']:+.2f} · aligned contract flow {r['flow']:+.2f} · displayed depth {r['depth']:+.2f}")
    if r['onset_lead']>=10:
        st.caption(f"Modeled onset at least 10s ahead ({r['onset_lead']:.0f}s); actual onset unknown.")
    else:
        st.caption('Target lead only — model does not establish 10s advance notice of trend onset.')
    st.caption('Executed flow supports the hypothesis; displayed depth is context only. Cancellation attribution, crowd intent and actual lead time are unverified.')


def price_panel58(radar,row,n,now,data):
    state=st.session_state.setdefault('price58',{'pending':{},'done':[],'latest':{}}); pending=state['pending']; done=state['done']; latest=state['latest']
    st.markdown('**Current round · Predictive Trend Intelligence**')
    # Resolve against sampled midpoint history, never extrapolate through settlement or missing data.
    for key,r in list(pending.items()):
        if r['n']!=n: continue
        if row and row[0]['slug']==r['slug']:
            for x in row[2]:
                if r['last']<x[0]<=r['due']+(1 if r['h']<=15 else 4):
                    if x[0]-r['last']>(2 if r['h']<=15 else 8): r['gap']=True
                    r['last']=x[0]; r['samples'].append(float(x[2]))
                    if x[0]>=r['due']:
                        if not r['gap']:
                            r.update(actual=float(x[2]),actual_low=min(r['samples']),actual_high=max(r['samples']))
                            done.append({k:v for k,v in r.items() if k!='samples'})
                        pending.pop(key,None); break
        if key in pending and now>r['due']+8: pending.pop(key,None)
    if len(done)>6000: del done[:-6000]
    rounds=state.setdefault('rounds582',{})
    end=(int(now)//(60*n)+1)*60*n
    batch=rounds.get(n)
    if batch and batch['end']!=end:
        rounds.pop(n,None); batch=None
    pre=st.session_state.setdefault('price591_pre',{}).get((n,end),[])
    # Pre-opening forecasts are separate from active-round publication.
    f=None; slug=None
    if row and abs(row[0]['end']-end)<2:
        slug=row[0]['slug']; settle=None
        start=pd.Timestamp.fromtimestamp(now,tz='UTC').floor(f'{n}min'); opening=opening_feed_v57(); target,_=opening.get(n,start)
        with radar.feed.lock: tick=radar.feed.oracle
        if n==60: tick=opening.hourly(start)
        if target and tick and data is not None:
            sigma=float(np.log(data[0].close).diff().dropna().tail(60).std())
            settle=settlement_read(tick[1],target[0],row[0]['end']-now,now-tick[0],sigma,None)
        f=price_features58(row,n,now,settle)
    history=state.setdefault('event_history602',{})
    for key in list(history):
        if key[1]<now-7200: history.pop(key,None)
    log=history.setdefault((n,end),[])
    gate=state.setdefault('structural_gate',{}).setdefault(n,{})
    if n!=5 and f is None: structural_gate(gate,n,slug,None,None)
    if n==5:
        for (market, _), entries in history.items():
            if market==5: microburst_track(entries,row,now)
        if f is None:
            _,gate['status']=microburst_gate(gate,slug,None,None)
            if trend_legs60(batch):
                batch['invalidated']=gate['status']; batch=microburst_withdraw(batch,now,gate['status']); batch.pop('published_target',None); rounds[n]=batch; log.append(batch)
    strategic_candidate=None
    if f is not None:
        horizons=[h for h in PRICE_HORIZONS58[n] if f['remaining']>h+2 and (h>=15 or f.get('streaming')) and (n!=5 or f['stamp']+h-now>=2)]
        if horizons and (not batch or f['stamp']>batch.get('quote_stamp',batch['created'])):
            count=(len(pre) if batch is None else batch['count'])+1
            ctx=cross_context59(radar,n,now)
            visual=[]
            for h in horizons:
                baseline=price_prediction58(f,h,done,n)
                center,low,high,method,raw,k,cal_n=calibrated_prediction601(f,h,done,n,ctx)
                r=dict(model_revision="microburst3" if n==5 else None,raw_pred=raw,cal_factor=k,cal_n=cal_n,baseline_pred=baseline[0],baseline_low=baseline[1],baseline_high=baseline[2],origin="current",n=n,h=h,slug=slug,p=f['p'],feature=f['feature'],verified=f['verified'],created=f['stamp'],due=f['stamp']+h,last=f['stamp'],samples=[f['p']],gap=False,pred=center,low=low,high=high,method=method)
                visual.append(dict(r))
            candidate=dict(n=n,ctx=ctx,end=end,count=count,created=now,f=dict(f),visual=visual,slug=slug,quote_stamp=f['stamp'])
            strategic_candidate=dict(candidate,visual=list(visual))
            if n!=5:
                accepted,status=structural_gate(gate,n,slug,f,candidate)
                gate['status']=status
                if accepted is None: candidate['visual']=[]
            if n==5:
                movement=max(abs(r['pred']-f['p']) for r in visual)
                st.caption(f'5m scan: {len(visual)} horizons · largest anchor-to-endpoint estimate {movement:.1%} (10 pp filter applies to ordered legs) · '+('fast WebSocket mode' if f['streaming'] else 'slower quote mode, 15–45s only'))
                # Sample all forecasts, including those below publication threshold.
                last_trial=state.get('microburst_trial_stamp',-1e9)
                if f['stamp']-last_trial>=5:
                    state['microburst_trial_stamp']=f['stamp']
                    for r in visual:
                        pending[(n,end,'research',f['stamp'],r['h'])]=dict(r,samples=list(r['samples']))
            if n==5:
                accepted,gate['status']=microburst_gate(gate,slug,f,candidate)
                if accepted is None: candidate['visual']=[]; candidate['withdrawal']=gate['status']
                if trend_legs60(batch) and not trend_legs60(candidate): batch['invalidated']=gate['status']
            if forecast_changed602(batch,candidate,n,now):
                batch=candidate; rounds[n]=batch; log.append(batch)
                if n==5: microburst_register(batch)
                if n!=5:
                    for r in visual if trend_legs60(batch) else []:
                        pending[(n,end,count,r['h'])]=dict(r,samples=list(r['samples']))
    strategic_panel(strategic_candidate,row,radar.feed.extras(),time.time(),n)
    st.caption('Feed: '+('WebSocket · micro-trend enabled' if f and f.get('micro') is not None and f.get('mid_speed') is not None else 'WebSocket · warming up' if f and f.get('streaming') else 'REST fallback / warming up') )
    if n==5: st.caption('5m stability: '+gate.get('status','Scanning'))
    if n==5 and f is None: st.caption('5m scan blocked: needs at least 7s of history, 8 distinct samples, recent synchronized quotes and spread at most 8 pp. Check feed diagnostics.')
    if n!=5: st.caption('Broader trend: '+(gate.get('status','Warming up') if f is not None else 'Stale / warming up — no active forecast'))
    st.caption(f"Continuous scanning · {sum(bool(trend_legs60(x)) for x in log)} supported forecast updates this round · minimum 10 pp / {trend_duration(n)}s · no fixed limit")
    if log:
        with st.expander('Current-round publication history',expanded=False):
            for old in reversed(log[-20:]):
                legs=trend_legs60(old)
                st.caption(f"Update {old['count']} · {max(0,int(end-old['created']))}s remaining at publication · "+(' / '.join(f"{r['side']} {r['entry']:.1%} → {r['exit']:.1%}" for r in legs) or old.get('withdrawal','Trend withdrawn')))
                if n==5 and old.get('published_target'): st.caption('Target outcome: '+old['published_target']['result']+(' · '+old['invalidated'] if old.get('invalidated') else ''))
    if batch and trend_legs60(batch) and ((n==5 and f is not None and not batch.get('pre') and now<max(r['due'] for r in batch['visual'])) or (n!=5 and f is not None and horizons and gate.get('status','').endswith('established broader trend') and not batch.get('pre'))):
        visual=batch['visual']; original=batch['f']; age=max(0,int(now-batch['created']))
        expired=now>=max(r['due'] for r in visual)
        changed=f is not None and (abs(f['p']-original['p'])>=.08 or abs(f['velocity']-original['velocity'])*30>=.08 or (original['verified'] and (not f['verified'] or abs(f['settle']-original['settle'])>=.12)))
        status='Expired · historical forecast' if expired else 'Stale data · locked forecast' if f is None else 'Conditions changed · locked forecast' if changed else 'Active · locked forecast'
        st.caption(f"{status} · published {age}s ago · {'settlement reference available' if original['verified'] else 'settlement reference unavailable at publication'}")
        price_visual581(original,visual,original['stamp'],n,origin_label='Opening (est.)' if batch.get('pre') else 'Published',batch=batch,live_now=now,invalid=changed or f is None,observed_history=row[2] if row and row[0].get('slug')==batch.get('slug') else ())
        if pre:
            with st.expander('Pre-opening prediction history',expanded=False):
                for old in pre:
                    if not old['visual']: continue
                    lo=min(r['low'] for r in old['visual']); hi=max(r['high'] for r in old['visual'])
                    st.caption(f"Prediction {old['count']} · {end-60*n-old['created']:.0f}s before opening · UP {lo:.1%}–{hi:.1%} / DOWN {1-hi:.1%}–{1-lo:.1%}")
        with st.expander('Detailed locked percentage forecast table',expanded=False):
            table=[{'Horizon':f"{r['h']}s",'UP forecast':f"{r['pred']:.1%}",'UP low–high':f"{r['low']:.1%}–{r['high']:.1%}",'DOWN forecast*':f"{1-r['pred']:.1%}",'DOWN low–high*':f"{1-r['high']:.1%}–{1-r['low']:.1%}",'Model':r['method']} for r in visual]
            st.dataframe(pd.DataFrame(table),hide_index=True,use_container_width=True,height=218)
    else:
        st.caption('Scanning for a supported trend and sufficient fresh observations.')
        price_visual581(n=n)
    st.caption('DOWN is the complement of modeled UP midpoint. No fixed publication quota. History is session-local; forecasts cover listed horizons, not necessarily the entire remaining round.')
    r=[x for x in done if x['n']==n]
    if r:
        st.caption(f"Completed {len(r)} · endpoint MAE {100*np.mean([abs(x['pred']-x['actual']) for x in r]):.2f} pp vs unchanged-price baseline {100*np.mean([abs(x['p']-x['actual']) for x in r]):.2f} pp")
    else: st.caption('Accuracy not yet measured; forecasts are experimental.')
    cal=[x for x in r if 'raw_pred' in x]
    if cal: st.caption(f"Calibrated vs raw endpoint MAE: {100*np.mean([abs(x['pred']-x['actual']) for x in cal]):.2f} vs {100*np.mean([abs(x['raw_pred']-x['actual']) for x in cal]):.2f} pp ({len(cal)} endpoints)")
    paired=[x for x in r if 'baseline_pred' in x]
    if paired: st.caption(f"Shared-trend MAE {100*np.mean([abs(x['pred']-x['actual']) for x in paired]):.2f} pp vs independent {100*np.mean([abs(x['baseline_pred']-x['actual']) for x in paired]):.2f} pp ({len(paired)} matched trials)")


def next_price_panel583(radar,row,n,now,start):
    st.markdown('**Next round · Predictive Trend Intelligence**')
    begin=start.timestamp(); end=begin+60*n
    state=st.session_state.setdefault('price591_pre',{})
    for key in list(state):
        if key[1]<now-7200: state.pop(key,None)
    history=state.setdefault((n,end),[])
    batch=history[-1] if history else None
    lead=begin-now; f=None
    gate=st.session_state.setdefault('structural_pre_gate',{}).setdefault(n,{})
    if row and abs(row[0]['end']-end)<2 and 0<lead<=PRICE_PRELEAD583[n][0]:
        f=price_features58(row,n,now,None)
        if f is not None and (not batch or f['stamp']>batch.get('quote_stamp',batch['created'])):
            quote_lead=begin-f['stamp']
            if 0<quote_lead<=PRICE_PRELEAD583[n][0]+8:
                ctx=cross_context59(radar,n,now)
                base_open,_,_,_=price_prediction58(f,quote_lead,[],n)
                opening,_,_,_,_,_,_=calibrated_prediction601(f,quote_lead,[],n,ctx,origin="pre_open")
                anchor=dict(f,p=opening,down=1-opening,settle=opening,verified=False,stamp=begin,remaining=60*n)
                visual=[]; count=len(history)+1
                horizons=tuple(h for h in PRICE_HORIZONS58[n] if h>=15 or f.get('streaming'))
                for h in horizons:
                    baseline_anchor=dict(anchor,p=base_open,down=1-base_open,settle=base_open)
                    baseline=price_prediction58(baseline_anchor,h,[],n)
                    pred,lo,hi,method,raw,k,cal_n=calibrated_prediction601(anchor,h,st.session_state.get("price59_pre_done",[]),n,ctx,quote_lead,origin="pre",learn_stamp=now)
                    pad=f['vol']*math.sqrt(quote_lead)*.8
                    r=dict(model_revision="microburst3" if n==5 else None,origin="pre",p=anchor["p"],verified=False,raw_pred=raw,cal_factor=k,cal_n=cal_n,h=h,due=begin+h,pred=pred,low=max(.01,lo-pad),high=min(.99,hi+pad),method=method)
                    visual.append(r)
                candidate=dict(n=n,ctx=ctx,end=end,created=now,f=anchor,visual=visual,slug=row[0]['slug'],count=count,pre=True,quote_stamp=f['stamp'])
                if n!=5:
                    accepted,status=structural_gate(gate,n,row[0]['slug'],f,candidate)
                    gate['status']=status
                    if accepted is None: candidate['visual']=[]
                if n==5:
                    accepted,gate['status']=microburst_gate(gate,row[0]['slug'],f,candidate)
                    if accepted is None: candidate['visual']=[]; candidate['withdrawal']=gate['status']
                if forecast_changed602(batch,candidate,n,now):
                    batch=candidate; history.append(batch)
                    trials=st.session_state.setdefault('price59_pre_trials',{})
                    for r in visual if trend_legs60(batch) else []:
                        baseline=price_prediction58(baseline_anchor,r['h'],[],n)
                        trials[(n,end,count,r['h'])]=dict(r,n=n,slug=row[0]['slug'],begin=begin,last=begin,samples=[],gap=False,baseline_pred=baseline[0],baseline_low=max(.01,baseline[1]-pad),baseline_high=min(.99,baseline[2]+pad))
    st.caption('Feed: '+('WebSocket · micro-trend enabled' if f and f.get('micro') is not None and f.get('mid_speed') is not None else 'WebSocket · warming up' if f and f.get('streaming') else 'REST fallback / warming up'))
    st.caption(f"Opens {start.tz_convert('America/New_York').strftime('%I:%M:%S %p ET')} · continuous pre-opening scan · {len(history)} updates · minimum 10 pp / {trend_duration(n)}s · no fixed limit")
    if n==5:
        if f is None:
            _,gate['status']=microburst_gate(gate,None,None,None)
            if trend_legs60(batch):
                batch=microburst_withdraw(batch,now,gate['status']); history.append(batch)
        st.caption('5m stability: '+gate.get('status','Scanning'))
    if n!=5:
        if f is None: structural_gate(gate,n,None,None,None)
        st.caption('Broader trend: '+(gate.get('status','Warming up') if f is not None else 'Stale / warming up — no active forecast'))
    if batch and f is not None and trend_legs60(batch) and (n==5 or gate.get('status','').endswith('established broader trend')):
        st.caption(f"Locked forecast · published {begin-batch['created']:.0f}s before opening · projected opening UP {batch['f']['p']:.1%}")
        price_visual581(batch['f'],batch['visual'],begin,n,origin_label='Opening (est.)',batch=batch,live_now=now)
        if len(history)>1:
            with st.expander('Earlier pre-opening forecasts',expanded=False):
                for old in reversed(history[-21:-1]):
                    if not old['visual']: continue
                    lo=min(r['low'] for r in old['visual']); hi=max(r['high'] for r in old['visual'])
                    st.caption(f"UP {lo:.1%}–{hi:.1%} / DOWN {1-hi:.1%}–{1-lo:.1%} · published {begin-old['created']:.0f}s before opening")
        st.caption('Forecast horizons start at next opening. Upcoming quote extrapolation; no verified settlement reference; adaptive endpoint model activates only after validation.')
    else:
        st.caption('Scanning within pre-opening window; waiting for a supported trend and fresh quotes.')
        price_visual581(n=n,origin_label='Opening (est.)')
        st.caption('No forecast if upcoming quotes are unavailable or insufficient.')


def score_pre59(rows,now):
    trials=st.session_state.setdefault('price59_pre_trials',{})
    done=st.session_state.setdefault('price59_pre_done',[])
    for key,r in list(trials.items()):
        row=rows.get(r['n'])
        if row and row[0]['slug']==r['slug']:
            for x in row[2]:
                if r['last']<x[0]<=r['due']+(1 if r['h']<=15 else 4):
                    if x[0]-r['last']>(2 if r['h']<=15 else 8): r['gap']=True
                    r['last']=x[0]
                    r['samples'].append(float(x[2]))
                    if x[0]>=r['due']:
                        if not r['gap'] and r['samples']:
                            done.append(dict(r,actual=float(x[2]),actual_low=min(r['samples']),actual_high=max(r['samples'])))
                        trials.pop(key,None); break
        if now>r['due']+8: trials.pop(key,None)
    if len(done)>6000: del done[:-6000]

def live_diagnostics611(radar,n,now,row,upcoming,errors,upcoming_errors):
    with st.expander('Live intelligence verification',expanded=False):
        for label,key,r,err in [('Current','current',row,errors),('Next round','next',upcoming,upcoming_errors)]:
            with radar.lock: stream=getattr(radar,'stream_diagnostics',{}).get((n,key))
            d=stream.diagnostics() if stream and callable(getattr(stream,'diagnostics',None)) else None
            st.markdown('**'+label+' feed**')
            if d:
                st.caption(f"Socket {'connected' if d['connected'] else 'disconnected'} · {d['messages']} messages · {d['reconnects']} reconnects · last message {d['age']}s ago · {d['books']}/2 books · book ages {d['book_ages']}s")
                if d['error']: st.warning(d['error'])
            else: st.caption('Socket not initialized')
            if r:
                st.caption('Quote source: '+', '.join(f"{side}: {b.get('source','REST')} ({now-b['ts']:.1f}s old)" for side,b in r[1].items()))
                f=price_features58(r,n,now)
                st.caption('Forecast features: '+('ready' if f else 'waiting for fresh contiguous history / acceptable spreads'))
                st.caption('Micro-trend: '+('available' if f and f.get('micro') is not None and f.get('mid_speed') is not None else 'not ready'))
                st.caption('Recent trade events (5s): '+', '.join(f"{side}: {b.get('trade_n',0)}" for side,b in r[1].items()))
            else: st.caption(err.get(n,'No usable quotes'))
        ctx=cross_context59(radar,n,now)
        st.caption('Shared BTC trend context: '+('available' if ctx else 'unconfirmed'))
        current=st.session_state.get('price58',{}); pre=st.session_state.get('price59_pre_done',[])
        for label,records in [('Current',current.get('done',[])),('Next round',pre)]:
            rr=[r for r in records if r.get('n')==n and r.get('actual') is not None]
            counts={}
            for r in rr: counts.setdefault((r.get('h'),r.get('verified')),set()).add(r.get('slug'))
            best=max((len(v) for v in counts.values()),default=0)
            st.caption(f'{label} ML: {len(rr)} completed endpoints · largest comparable group {best}/40 distinct rounds (validation still required)')
        batch=current.get('rounds582',{}).get(n)
        if batch:
            methods=sorted(set(r.get('method','') for r in batch.get('visual',[])))
            st.caption('Last current forecast methods: '+' | '.join(methods))
        else: st.caption('No current forecast batch yet')
        with radar.lock:
            btc_error=getattr(radar,'btc_error',''); btc_errors=getattr(radar,'btc_error_count',0)
        if btc_error: st.warning('BTC trend engine: '+btc_error)
        st.caption(f'BTC trend engine errors since startup: {btc_errors}')
        st.caption('These are live readiness indicators, not proof of predictive accuracy or profit.')

def radar_panel():
    st.subheader('Trend Opportunity Radar · paper research')
    st.caption('Public CLOB WebSocket · 250 ms quote sampling target · REST fallback · experimental micro-trend and order-flow forecasts; no profit guarantee.')
    learning_panel61()
    radar=radar_feed_v613()
    if 'radar_positions54' not in st.session_state: st.session_state.radar_positions54=[]
    with st.expander("Paper research settings",expanded=False):
        shares=st.number_input('Paper shares per entry',min_value=1.,max_value=1000.,value=10.,step=1.)
        fee=st.number_input('Assumed total round-trip fee per share ($)',min_value=0.,max_value=1.,value=.02,step=.01,format='%.3f')
        low,high=st.slider('Low-price observation band (%)',1,99,(20,50))
    @st.fragment(run_every='0.75s')
    def show():
        rows,errors=radar.get(); upcoming,upcoming_errors=radar.get_upcoming(); now=time.time(); positions=st.session_state.radar_positions54
        update_movement_trials(rows,now,shares)
        score_pre59(rows,now)
        for r in st.session_state.get('next51_trials',{}).values():
            if not r.get('actual_open') and now>=pd.Timestamp(r['start']).timestamp():
                target,_=opening_feed_v57().get(r['market_minutes'],pd.Timestamp(r['start']))
                if target: r['actual_open']=target[0]
        forecast_data,_=radar.bg.get('candles',90)
        forecast_extra=radar.feed.extras()
        if forecast_data is not None: forecast_extra.update(forecast_chart(forecast_data[0]))
        market_tabs=st.tabs(['15-minute market','1-hour market','5-minute market'])
        for n,tab in zip((15,60,5),market_tabs):
            with tab:
                start=pd.Timestamp.fromtimestamp(now,tz='UTC').floor(f'{n}min')+pd.Timedelta(minutes=n)
                bias=radar.next_bias(n,now)
                row=rows.get(n); current_end=start.timestamp()
                current_valid=bool(row and abs(row[0]['end']-current_end)<2 and now<row[0]['end'] and all(0<=now-b['ts']<=3 for b in row[1].values()))
                upcoming_row=upcoming.get(n)
                upcoming_valid=bool(upcoming_row and abs(upcoming_row[0]['end']-(start+pd.Timedelta(minutes=n)).timestamp())<2 and now<start.timestamp() and all(0<=now-b['ts']<=3 for b in upcoming_row[1].values()))
                try:
                    live_diagnostics611(radar,n,now,row if current_valid else None,upcoming_row if upcoming_valid else None,errors,upcoming_errors)
                except Exception as exc:
                    st.warning('Diagnostic panel unavailable ('+type(exc).__name__+'); prediction dashboard continues.')
                st.markdown('#### Current market · live cash-out')
                st.caption(f"{max(0,int(current_end-now))//60}:{max(0,int(current_end-now))%60:02d} remaining · trend: {bias['side'] if bias else 'Unavailable'}")
                compact_cashout(row if current_valid else None,n,bias,now,shares,fee,low,high)
                with st.container(height=160):
                    st.markdown('**Major movement radar · paper scenarios**')
                    scenario_panel(radar,row if current_valid else None,n,bias,now,shares,fee,forecast_data)
                with st.container(height=1050):
                    price_panel58(radar,row if current_valid else None,n,now,forecast_data)
                st.markdown('#### Next-round settlement forecast')
                with st.container(height=340):
                    next_settlement_panel(radar,n,now,bias,start,forecast_extra,forecast_data)
                with st.container(height=1050):
                    next_price_panel583(radar,upcoming_row if upcoming_valid else None,n,now,start)
                st.markdown('#### Next market · cash-out projections')
                compact_cashout(upcoming_row if upcoming_valid else None,n,bias,now,shares,fee,low,high,True)
                with st.expander('Trend, quote and cash-out details',expanded=False):
                    with st.container(height=400):
                        st.caption('Next round starts '+start.tz_convert('America/New_York').strftime('%I:%M:%S %p ET'))
                        if bias:
                            st.metric('Underlying trend (not settlement)',bias['side']); st.write(bias['label'])
                            st.caption(f"Immediate {bias['fast']:+.1f} | short {bias['short']:+.1f} | primary {bias['primary']:+.1f} | broader {bias['broad']:+.1f} bps")
                            st.caption(f"Trend age {int(bias['duration'])}s • agreement score {bias['score']:+.2f} (not probability) • direction flips {bias['flips']} • state changes {bias['changes']}")
                            st.caption('Completed-candle structure: '+({1:'Higher highs/lows',-1:'Lower highs/lows',0:'Mixed / unavailable'}[bias['structure']]))
                            if bias['pending']: st.caption(f"Pending {bias['pending']} • {bias['progress']:.0f}/{bias.get('wait',bias['confirm']*(2 if bias['pending']=='NEUTRAL' else 1))}s confirmation")
                        else: st.caption('Sustained trend: warming up, missing history or stale BTC data')
                        if current_valid: scalp_radar_display(row,n,bias,now,shares,fee,low,high)
                        else: st.caption('Current quotes: '+errors.get(n,'awaiting fresh active-market quotes'))
                        if upcoming_valid: scalp_radar_display(upcoming_row,n,bias,now,shares,fee,low,high,True)
                        else: st.caption('Upcoming quotes: '+upcoming_errors.get(n,'not available yet'))
                with st.expander('Current-round settlement and reference feed',expanded=False):
                    with st.container(height=340):
                        settlement_panel(radar,n,now,bias)
                with st.expander('Paper entries and contract chart',expanded=False):
                    with st.container(height=400):
                        if not current_valid:
                            st.caption("Waiting for fresh active-market quotes."); continue
                        m,books,hist=row
                        st.markdown('**Current market · paper positions and chart**')
                        trend=trend_stage(hist,n,bias)
                        if trend:
                            side,stage,fast,slow,change=trend
                            st.write(f'{side.upper()} bias | {stage} | BTC short move {fast:+.1f} bps | contract midpoint move {change*100:+.1f} pp')
                            if low<=books[side]['ask']*100<=high and stage=='Contract momentum aligned': st.info('Low-price observation band + directional confirmation (experimental).')
                        else: st.caption('Collecting uninterrupted trend history')
                        for s,b in books.items():
                            st.write(f"{s.upper()} bid {b['bid']*100:.1f}% | ask {b['ask']*100:.1f}% | spread {(b['ask']-b['bid'])*100:.1f} pp | top size {b['az']:.1f} shares")
                            if st.button(f'Paper buy {s.upper()}',key=f'buy-{n}-{s}',disabled=b['az']<shares or m['end']-now<10):
                                positions.append(dict(slug=m['slug'],n=n,side=s,entry=b['ask'],shares=shares,fee=fee,end=m['end'],status='Open',time=now,entry_bid=b['bid'],entry_spread=b['ask']-b['bid'],peak_bid=b['bid'] if b['bs']>=shares else None,trough_bid=b['bid'] if b['bs']>=shares else None))
                        if len(hist)>1:
                            chart=pd.DataFrame(hist,columns=['time','BTC','UP','DOWN']); chart['time']=pd.to_datetime(chart.time,unit='s',utc=True); st.line_chart(chart.set_index('time')[['UP','DOWN']]*100,height=240)
        with st.expander("Forecast trials and outcome entry",expanded=False):
            with st.container(height=400):
                next_trials_panel(now)
                price_records=st.session_state.get('price58',{}).get('done',[])
                if price_records:
                    st.download_button('Export independent price forecast trials',pd.DataFrame(price_records).to_csv(index=False),'price58.csv','text/csv')
                    for (pn,ph),rr in pd.DataFrame(price_records).groupby(['n','h']):
                        st.caption(f'{pn}m / {ph}s: {len(rr)} trials · point MAE {100*(rr.pred-rr.actual).abs().mean():.2f} pp · baseline {100*(rr.p-rr.actual).abs().mean():.2f} pp · low/high MAE {100*(rr.low-rr.actual_low).abs().mean():.2f}/{100*(rr.high-rr.actual_high).abs().mean():.2f} pp')
                pre59=st.session_state.get('price59_pre_done',[])
                if pre59:
                    df59=pd.DataFrame(pre59)
                    st.download_button('Export next-round cross-trend trials',df59.to_csv(index=False),'price59_pre.csv','text/csv')
                    for (mn,hh),g in df59.groupby(['n','h']):
                        st.caption(f"Next {mn}m / {hh}s: {len(g)} trials · cross-trend MAE {100*(g.pred-g.actual).abs().mean():.2f} pp · independent baseline {100*(g.baseline_pred-g.actual).abs().mean():.2f} pp")
                movement=list(st.session_state.get('movement_trials57',{}).values())
                if movement:
                    st.caption(f'Major movement trials: {len(movement)} · observed dips {sum(r["dip_seen"] is not None for r in movement)} · subsequent recovery bids {sum(r["recovery_seen"] is not None for r in movement)}')
                    st.download_button('Export movement scenario CSV',pd.DataFrame(movement).to_csv(index=False),'movement57.csv','text/csv')
                st.markdown('### Current-round settlement trials')
                trials4=st.session_state.get('settlement_v51_trials',{})
                for key,r in list(trials4.items())[-20:]:
                    if now>=r['end']:
                        r['outcome']=st.selectbox(f"{r['market_minutes']}m | {r['start']} | {r.get('lead',0):.0f}s | {r['direction']}",['Unresolved','UP','DOWN'],index=['Unresolved','UP','DOWN'].index(r['outcome']),key='settle4'+key)
                if trials4:
                    resolved=[r for r in trials4.values() if r['outcome']!='Unresolved']
                    for n4 in (5,15,60):
                        rr=[r for r in resolved if r['market_minutes']==n4]; directional=[r for r in rr if r['direction']!='NEUTRAL']
                        if rr: st.caption(f"{n4}m: {sum(r['direction']==r['outcome'] for r in directional)}/{len(directional)} directional correct; {len(rr)-len(directional)} neutral; Brier {sum((r['p_up']-int(r['outcome']=='UP'))**2 for r in rr)/len(rr):.3f}")
                    st.download_button('Export current-round trials CSV',pd.DataFrame(list(trials4.values())).to_csv(index=False),'settlement_v51.csv','text/csv')
                st.caption('One snapshot 5–15 seconds before close, while dashboard is active. Enter official outcomes manually; session storage only.')
        with st.expander("Paper positions and performance analytics",expanded=False):
            with st.container(height=420):
                st.markdown('### Paper positions')
                for i,p in enumerate(positions):
                    row=rows.get(p['n']); quote=None
                    if p['status']=='Open' and now>=p['end']: p['status']='Expired – unresolved'
                    if p['status']=='Open' and row and row[0]['slug']==p['slug']:
                        b=row[1][p['side']]
                        if 0<=now-b['ts']<=15: quote=b
                    label=f"{p['n']}m {p['side'].upper()} | {p['shares']:g} shares @ {p['entry']*100:.1f}% | {p['status']}"
                    st.write(label)
                    if quote:
                        if quote['bs']>=p['shares']:
                            bid=quote['bid']; peak=p.get('peak_bid'); trough=p.get('trough_bid')
                            p['peak_bid']=bid if peak is None else max(peak,bid)
                            p['trough_bid']=bid if trough is None else min(trough,bid)
                            p['observed_best_net']=(p['peak_bid']-p['entry']-p['fee'])*p['shares']
                            p['observed_worst_net']=(p['trough_bid']-p['entry']-p['fee'])*p['shares']
                            st.caption(f"Observed executable-size bid range: {p['trough_bid']*100:.1f}–{p['peak_bid']*100:.1f}% | best/worst paper P/L ${p['observed_best_net']:+.2f} / ${p['observed_worst_net']:+.2f}")
                        position_bias=radar.next_bias(p['n'],now)
                        projection=scalp_projection(row[2],quote,p['n'],p['side'],position_bias,now,p['end'],p['shares'],p['fee'],low,high)
                        plan=cashout_plan(projection,quote,position_bias,now,p['end'],p['fee'],entry=p['entry'],peak=p.get('peak_bid'),shares=p['shares'])
                        plan=stable_target(plan,quote,position_bias,now,p['end'],('position',i,p['slug']),p['entry'],p['fee'])
                        cashout_display(plan,opened=True)
                        if plan is not None: p.update(last_cashout_target=plan['target'],last_cashout_low=plan['lower'],last_cashout_high=plan['upper'],last_cashout_review=plan['review'],last_cashout_time=now)
                        if quote['bs']>=p['shares']:
                            gain=quote['bid']-p['entry']-p['fee']
                            if p['end']-now<=30: st.warning('Paper exit review — expiry approaching')
                            elif projection and (not projection['aligned'] or projection['change']<-.015): st.warning('Paper exit review — trend / quote weakening')
                            elif gain>=.08: st.info('Paper profit-taking review — observed net gain at least 8 percentage points')
                        pnl=(quote['bid']-p['entry']-p['fee'])*p['shares']; st.caption(f'Bid-marked net P/L ${pnl:+.2f} (assumed fees)')
                        if st.button('Paper exit',key=f'exit-{i}',disabled=quote['bs']<p['shares']): p.update(status='Closed',exit=quote['bid'],pnl=pnl,exit_time=now,exit_kind='Manual paper exit')
                    elif p['status']=='Expired – unresolved':
                        outcome=st.selectbox('Verified official outcome', ['Unresolved','UP','DOWN'],key=f'resolve-{i}')
                        if st.button('Record settlement',key=f'settle-{i}',disabled=outcome=='Unresolved'):
                            value=float(outcome.lower()==p['side']); p.update(status='Settled',exit=value,pnl=(value-p['entry']-p['fee'])*p['shares'],exit_time=p['end'],exit_kind='Verified settlement')
                if positions:
                    st.metric('Closed / settled paper net P/L',f"${sum(p.get('pnl',0) for p in positions):+.2f}")
                    st.download_button('Export paper trades CSV',pd.DataFrame(positions).to_csv(index=False),'radar_paper.csv','text/csv')
                scalp_analytics(positions)
                st.caption('Simulated fills at observed top-of-book only, no actual orders. Fees are manually assumed; latency, partial fills and slippage can worsen execution. Positions are session-only; export before closing.')
    show()
    with st.expander('Optional five-minute ML research',expanded=False):
        ml5_training_panel()


if __name__=='__main__':
    st.set_page_config(page_title='BTC Hybrid V6.1.1 · 5m / 15m / 1h',page_icon='📈')
    st.title('BTC Hybrid V6.0.1 · 5m / 15m / 1h'); st.caption('Paper research only • experimental, uncalibrated models • no trading')
    radar_panel()
    st.divider()
    legacy_enabled=st.checkbox('Show legacy hourly research (optional)',value=False)
    if not legacy_enabled:
        old_engine=st.session_state.pop('event_engine_v44',None)
        if old_engine is not None: old_engine.stop()
    else:
        st.subheader('Original hourly predictor · legacy research only')
        st.caption('This legacy section uses Chainlink/Coinbase, not Binance BTC/USDT. For automatic hourly targets use the radar above. Leave target at zero to disable.')
        feed=live_v44(); bg=background_v35(); hour=pd.Timestamp.now(tz='UTC').floor('h'); end=hour+pd.Timedelta(hours=1)
        st.write('Market start (ET): '+hour.tz_convert('America/New_York').strftime('%b %d %I:%M %p %Z'))
        source=st.selectbox('Reference feed (verify contract rules)',['Chainlink BTC/USD','Coinbase BTC/USD proxy'])
        target=st.number_input('Exact price to beat from contract',min_value=0.,value=0.,step=.01,format='%.2f',key='target_'+str(hour)+source)
        tracking=st.checkbox('Enable paper prediction logging (shared app storage)',value=False)
        st.caption('One snapshot per model per 5-minute interval. Logs may disappear on cloud restart. Do not enter personal information.')
        config=(source,target,end.isoformat())
        engine=st.session_state.get('event_engine_v44')
        if engine is None or st.session_state.get('event_config_v44')!=config or not engine.thread.is_alive():
            if engine is not None: engine.stop()
            engine=EventEngine(feed,bg,source,target,end)
            st.session_state['event_engine_v44']=engine; st.session_state['event_config_v44']=config
        @st.fragment(run_every='2s')
        def dashboard():
            now=pd.Timestamp.now(tz='UTC')
            if now>=end: st.rerun()
            if not engine.thread.is_alive(): st.rerun()
            result,error,updates=engine.touch()
            a,b=st.columns(2); seconds=(end-now).total_seconds()
            b.metric('Time remaining',f'{int(seconds)//60}:{int(seconds)%60:02d}')
            last,oracle,live_flow,live_count=feed.snapshot(); live_tick=oracle if source.startswith('Chainlink') else last
            fresh=live_tick is not None and 0<=time.time()-live_tick[0]<=15
            a.metric('Reference price',f'${live_tick[1]:,.2f}' if fresh else 'Unavailable')
            if not fresh: st.warning('Selected feed warming up or stale. No prediction.'); return
            if not target: st.info('Enter the exact target to start predictions.'); return
            if result is None: st.warning(error or 'Prediction engine warming up'); return
            if time.time()-result['completed']>3 or not 0<=time.time()-result['tick'][0]<=15:
                st.warning('Prediction snapshot stale; waiting for fresh calculation.'); return
            now=result['now']; seconds=result['seconds']; tick=result['tick']; price=result['price']; flow=result['flow']; count=result['count']
            c=result['c']; candle_source=result['candle_source']; extra=result['extra']; spot=result['spot']; spot_error=result['spot_error']; fut=result['fut']; fut_error=result['fut_error']
            probs=result['probs']; eff=result['eff']; sigma=result['sigma']; score=result['score']; e9=result['e9']; e21=result['e21']
            st.caption(f"Prediction input age: {time.time()-tick[0]:.2f}s • Compute: {result['ms']:.1f} ms • Snapshot age: {time.time()-result['completed']:.2f}s • Updates: {updates}")
            st.caption('Event-driven engine: up to 4 calculations/sec; 2-second dashboard refresh. Prediction uses the snapshot price below.')
            st.write(f'Prediction reference price: ${price:,.2f}')
            st.write('60-second executed trade imbalance: '+(f'{flow:+.1%} ({count} trades)' if flow is not None else 'warming up / unavailable'))
            st.caption('Historical candle source: '+candle_source)
            with st.expander('Additional market information',expanded=True):
                st.dataframe(pd.DataFrame([{'Signal':k,'Value':round(v,6)} for k,v in extra.items()]),hide_index=True)
                st.caption('Depth: +/- 10 basis points; CVD in BTC; flow and depth are signed fractions. Kraken comparison and futures metrics are context only. Kraken ticker freshness measures receipt, not exchange event time.')
                if spot is None: st.caption('Kraken spot: '+str(spot_error))
                if fut is None: st.caption('Kraken futures: '+str(fut_error))
                if 'depth' not in extra: st.caption('Order book unavailable / warming up')
                if 'flow_300' not in extra: st.caption('Five-minute trade coverage incomplete')
            with st.expander('Liquidity sweep radar',expanded=True):
                if 'sweep_signal' not in extra: st.caption('Warming up: requires 5.5 minutes of retained Coinbase trades.')
                else:
                    st.write(f"Recent high ${extra['sweep_high']:,.2f} | low ${extra['sweep_low']:,.2f}")
                    signal=extra['sweep_signal']
                    st.write('Bullish low sweep / reclaim' if signal>0 else 'Bearish high sweep / rejection' if signal<0 else 'No recent confirmed price-pattern sweep')
                    if signal: st.caption('Trade-flow confirmation: '+('Yes' if extra.get('sweep_confirmed') else 'No'))
                st.caption('Coinbase price-pattern proxy; cannot observe hidden stops or prove liquidations. Experimental thresholds.')
            with st.expander('Pressure intelligence engine',expanded=True):
                rows=[]
                for n in (1,5,15,30,60,300):
                    key=f'pressure_ratio_{n}'
                    if key in extra:
                        ratio=extra[key]
                        rows.append({'Window':f'{n}s','Buy BTC':round(extra[f'pressure_buy_{n}'],4),'Sell BTC':round(extra[f'pressure_sell_{n}'],4),'Buy share':f'{(ratio+1)/2:.1%}','Trades':extra[f'pressure_count_{n}']})
                    else: rows.append({'Window':f'{n}s','Buy share':'Warming up / unavailable'})
                st.dataframe(pd.DataFrame(rows).fillna(''),hide_index=True)
                if 'pressure_acceleration' in extra: st.metric('5s pressure acceleration',f"{extra['pressure_acceleration']:+.2f}")
                if 'pressure_signal' in extra:
                    signal=extra['pressure_signal']
                    st.metric('Pressure signal','Bullish' if signal>=.15 else 'Bearish' if signal<=-.15 else 'Neutral / mixed',f'{signal:+.2f}',delta_color='off')
                    flags=[name for key,name in [('pressure_absorption','Possible absorption'),('pressure_divergence','Price/flow divergence'),('pressure_exhaustion','Possible exhaustion'),('pressure_reversal','Pressure reversal')] if extra.get(key)]
                    st.write(' | '.join(flags) if flags else 'No flagged pressure pattern')
                else: st.caption('Waiting for at least 60 seconds of retained trade history and sufficient trades.')
                st.caption('Coinbase executed taker volume only. Experimental thresholds; absorption and exhaustion are proxies. Pressure has at most 5% hybrid weight; neutral signals do not alter the baseline.')
            with st.expander('Price action intelligence',expanded=True):
                labels={0:'None',1:'Bullish engulfing',-1:'Bearish engulfing',2:'Hammer',-2:'Shooting star',3:'Doji'}
                directions={-1:'Bearish',0:'Mixed',1:'Bullish'}
                rows=[]
                for n in (1,5,15,30):
                    k=f'chart_{n}m_'
                    if k+'structure' not in extra: continue
                    rows.append({'Chart':f'{n}m','Structure':directions[extra[k+'structure']], 'BOS':directions[extra[k+'bos']] if extra[k+'bos'] else 'None','CHoCH':directions[extra[k+'choch']] if extra[k+'choch'] else 'None','Pattern':labels[extra[k+'pattern']], 'Support':round(extra[k+'support'],2),'Resistance':round(extra[k+'resistance'],2)})
                if rows: st.dataframe(pd.DataFrame(rows),hide_index=True)
                else: st.caption('Waiting for valid closed OHLC bars.')
                if 'chart_signal' in extra: st.metric('Chart signal',directions[int(np.sign(extra['chart_signal']))] if abs(extra['chart_signal'])>=.15 else 'Mixed',f"{extra['chart_signal']:+.2f}",delta_color='off')
                st.caption('Closed candles only; two-bar pivot confirmation. Higher timeframes require more complete history. Experimental 5% blend; not calibrated odds.')
            st.metric('Hybrid direction','UP' if probs['Hybrid']>=.5 else 'DOWN',f"UP model estimate {probs['Hybrid']:.1%}",delta_color='off')
            st.caption('Not calibrated odds. V3.5 adds an experimental 5% chart blend when directional; V3.4 baseline is retained. Weights are not trained.')
            st.write(f"Regime: {'Trending' if eff>=.30 else 'Mixed / choppy'} | Momentum votes {score:+d}/6 | Volatility {sigma:.3%}/min")
            st.dataframe(pd.DataFrame([{'Model':k,'Direction':'UP' if p>=.5 else 'DOWN','UP estimate':f'{p:.1%}'} for k,p in probs.items()]),hide_index=True)
            st.metric('Distance to target',f'${price-target:+,.2f}')
            if flow is None or abs(probs['Hybrid']-.5)<.1 or len({p>=.5 for p in probs.values()})>1: st.warning('Incomplete or mixed evidence; observation only.')
            if tracking:
                try: record(hour.isoformat(),int(seconds//300),probs,target,source+' | '+candle_source,now.isoformat(),extra)
                except sqlite3.Error as e: st.warning(f'Logging unavailable: {e}')
            chart=pd.DataFrame({'Historical close':c,'EMA 9':e9,'EMA 21':e21}).tail(120); st.line_chart(chart)
            st.caption('Labeled historical exchange candles drive trend and volatility. Chainlink spot stream is not an exact reconstruction of settlement averages. Verify official target and result.')
        dashboard()
        with st.expander('Paper accuracy tracker'):
            try:
                h=history()
                if h.empty: st.info('No predictions recorded yet.')
                else:
                    pending=h[(h.outcome.isna()) & (pd.to_datetime(h.hour,utc=True)+pd.Timedelta(hours=1)<=pd.Timestamp.now(tz='UTC'))]
                    if not pending.empty:
                        market=st.selectbox('Completed hour (UTC)',pending.hour.unique()); result=st.radio('Official resolved outcome',['UP','DOWN'],horizontal=True)
                        if st.button('Record verified result'):
                            with db() as con: con.execute('UPDATE forecasts SET outcome=? WHERE hour=? AND outcome IS NULL',(int(result=='UP'),market))
                            st.rerun()
                    settled=h.dropna(subset=['outcome']).copy()
                    if not settled.empty:
                        settled['correct']=((settled.p>=.5)==(settled.outcome==1)).astype(float); settled['brier']=(settled.p-settled.outcome)**2
                        # Separate lead time and source; repeated snapshots within one hour are correlated.
                        st.dataframe(settled.groupby(['source','bucket','model']).agg(n=('correct','size'),accuracy=('correct','mean'),brier=('brier','mean')).reset_index(),hide_index=True)
                    with db() as con: features=pd.read_sql_query('SELECT * FROM features',con)
                    st.download_button('Export market features CSV',features.to_csv(index=False),'btc_features.csv','text/csv')
                    st.download_button('Export forecast history CSV',h.to_csv(index=False),'btc_forecasts.csv','text/csv')
                    st.caption('Enter official results manually. Bucket is floor(minutes remaining / 5). Compare same source and lead-time bucket; snapshots across buckets are correlated.')
            except sqlite3.Error as e: st.warning(f'Tracker unavailable: {e}')
