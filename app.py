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

import json, threading, time, sqlite3, os
from collections import deque
import websocket

class LiveV31:
    def __init__(self):
        self.lock=threading.Lock(); self.trades=deque(maxlen=30000); self.oracle=None; self.connected_since=0; self.bids={}; self.asks={}; self.book_time=0; self.book_ready=False
        for kind in ('coinbase','oracle'):
            threading.Thread(target=self.loop,args=(kind,),daemon=True).start()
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
                elif kind=='coinbase' and d.get('type')=='match'  and d.get('product_id')=='BTC-USD':
                    t=pd.Timestamp(d['time']).timestamp(); p=float(d['price']); q=float(d['size']); side=d['side']
                    if side not in ('buy','sell') or not all(map(math.isfinite,(t,p,q))) or p<=0 or q<=0: return
                    with self.lock: self.trades.append((t,p,q,1 if side=='sell' else -1))
                elif kind=='oracle' and d.get('topic')=='crypto_prices_chainlink':
                    v=d['payload']; p=float(v['value']); t=float(v['timestamp'])/1000
                    if v.get('symbol','').lower()=='btc/usd' and p>0 and math.isfinite(p) and math.isfinite(t):
                        with self.lock:
                            if self.oracle is None or t>=self.oracle[0]: self.oracle=(t,p)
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
def live_v31(): return LiveV31()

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

class BackgroundV31:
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
def background_v31(): return BackgroundV31()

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

DB=os.environ.get('BTC_PAPER_DB','btc_paper_v3.sqlite')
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

if __name__=='__main__':
    st.set_page_config(page_title='BTC Hourly Hybrid V3.1',page_icon='📈')
    st.title('BTC Hourly Hybrid V3.1'); st.caption('Paper research only • experimental, uncalibrated models • no trading')
    feed=live_v31(); bg=background_v31(); hour=pd.Timestamp.now(tz='UTC').floor('h'); end=hour+pd.Timedelta(hours=1)
    st.write('Market start (ET): '+hour.tz_convert('America/New_York').strftime('%b %d %I:%M %p %Z'))
    source=st.selectbox('Reference feed (verify contract rules)',['Chainlink BTC/USD','Coinbase BTC/USD proxy'])
    target=st.number_input('Exact price to beat from contract',min_value=0.,value=0.,step=.01,format='%.2f',key='target_'+str(hour)+source)
    tracking=st.checkbox('Enable paper prediction logging (shared app storage)',value=False)
    st.caption('One snapshot per model per 5-minute interval. Logs may disappear on cloud restart. Do not enter personal information.')
    @st.fragment(run_every='2s')
    def dashboard():
        now=pd.Timestamp.now(tz='UTC')
        if now>=end: st.rerun()
        last,oracle,flow,count=feed.snapshot(); tick=oracle if source.startswith('Chainlink') else last
        col_a,col_b=st.columns(2); a=col_a.empty(); b=col_b.empty()
        seconds=(end-now).total_seconds(); b.metric('Time remaining',f'{int(seconds)//60}:{int(seconds)%60:02d}')
        if tick is None or not 0<=now.timestamp()-tick[0]<=15:
            a.metric('Reference price','Unavailable'); st.warning('Selected feed warming up or stale. No prediction. Check connection or explicitly choose proxy.'); return
        price=tick[1]; a.metric('Reference price',f'${price:,.2f}'); st.caption(f'Feed age: {now.timestamp()-tick[0]:.1f}s • 2-second dashboard refresh')
        st.write('60-second executed trade imbalance: '+(f'{flow:+.1%} ({count} trades)' if flow is not None else 'warming up / unavailable'))
        if not target: st.info('Enter the exact target to start predictions.'); return
        data,error=bg.get('candles',90)
        if data is None: st.warning(f'Candle data unavailable: {error}'); return
        df,candle_source=data; c=df.close.astype(float)
        now=pd.Timestamp.now(tz='UTC'); seconds=(end-now).total_seconds()
        if seconds<=0: st.rerun()
        last,oracle,flow,count=feed.snapshot(); tick=oracle if source.startswith('Chainlink') else last
        if tick is None or not 0<=now.timestamp()-tick[0]<=15: st.warning('Price became stale while loading candles.'); return
        if now.timestamp()-df.index[-1].timestamp()>150: st.warning('Historical candles became stale.'); return
        price=tick[1]; a.metric('Reference price',f'${price:,.2f}'); b.metric('Time remaining',f'{int(seconds)//60}:{int(seconds)%60:02d}')
        st.caption('Historical candle source: '+candle_source)
        if not callable(getattr(feed, "extras", None)):
            st.error("Incompatible cached live feed. Reboot the app to load V3.1.")
            return
        extra=feed.extras()
        spot,spot_error=bg.get('kraken',12); fut,fut_error=bg.get('futures',90)
        if spot is not None and last and 0<=now.timestamp()-last[0]<=10: extra['kraken_coinbase_basis_bps']=(spot/last[1]-1)*10000
        if fut: extra.update({'futures_'+k:v for k,v in fut.items()})
        probs,eff,sigma,score,e9,e21=enhanced(c,df,price,target,seconds/60,flow,extra)
        with st.expander('Additional market information',expanded=True):
            st.dataframe(pd.DataFrame([{'Signal':k,'Value':round(v,6)} for k,v in extra.items()]),hide_index=True)
            st.caption('Depth: +/- 10 basis points; CVD in BTC; flow and depth are signed fractions. Kraken comparison and futures metrics are context only. Kraken ticker freshness measures receipt, not exchange event time.')
            if spot is None: st.caption('Kraken spot: '+str(spot_error))
            if fut is None: st.caption('Kraken futures: '+str(fut_error))
            if 'depth' not in extra: st.caption('Order book unavailable / warming up')
            if 'flow_300' not in extra: st.caption('Five-minute trade coverage incomplete')
        st.metric('Hybrid direction','UP' if probs['Hybrid']>=.5 else 'DOWN',f"UP model estimate {probs['Hybrid']:.1%}",delta_color='off')
        st.caption('Not calibrated odds. V3 blends 80% V2 baseline with 20% new available signals; weights are experimental, not learned.')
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
