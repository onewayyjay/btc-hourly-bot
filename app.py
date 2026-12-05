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

if __name__=='__main__':
    st.set_page_config(page_title='BTC Hourly Dual Bot',page_icon='📈')
    st.title('BTC Hourly Dual Bot')
    st.caption('Research / paper trading only • Coinbase BTC-USD proxy')
    hour=pd.Timestamp.now(tz='UTC').floor('h')
    st.write('Current window (ET): '+hour.tz_convert('America/New_York').strftime('%b %d %I:%M %p %Z')+' – '+(hour+pd.Timedelta(hours=1)).tz_convert('America/New_York').strftime('%I:%M %p %Z'))
    target=st.number_input('Exact Polymarket price to beat ($)',min_value=0.,value=0.,step=.01,format='%.2f',key='target_'+str(hour))
    @st.fragment(run_every='10s')
    def dashboard():
        now=pd.Timestamp.now(tz='UTC')
        if now.floor('h')!=hour:
            st.rerun()
        try:
            df,price=fetch()
            now=pd.Timestamp.now(tz='UTC')
            if now.floor('h')!=hour: st.rerun()
            seconds=max(0,int(((hour+pd.Timedelta(hours=1))-now).total_seconds()))
            c=df.close.astype(float)
            moves,e9,e21,score,projected,p,sigma=models(c,price,target or price,seconds/60)
        except (requests.RequestException,ValueError,KeyError,TypeError,IndexError) as e:
            st.error(f'Data unavailable: {e}'); return
        a,b=st.columns(2); a.metric('BTC price',f'${price:,.2f}'); b.metric('Time remaining',f'{seconds//60}:{seconds%60:02d}')
        m,s=st.tabs(['Momentum','Statistical'])
        trend='Bullish' if score>=4 else 'Bearish' if score<=-4 else 'Mixed / choppy'
        with m:
            st.metric('Momentum',trend); st.caption(f'Net agreement: {score:+d}/6; not a probability')
            if target: st.metric('Experimental settlement signal','UP' if projected>=target else 'DOWN'); st.write(f'Damped trend projection: ${projected:,.2f}')
            d=c.diff(); g=d.clip(lower=0).ewm(alpha=1/14,adjust=False).mean().iloc[-1]; l=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean().iloc[-1]
            rsi=100-100/(1+g/l) if l>0 else (100 if g>0 else 50)
            st.dataframe(pd.DataFrame({'Indicator':[f'{n} min return' for n in (1,5,15,30,60)]+['RSI','Volume vs prior 20 min'], 'Value':[f'{math.expm1(x)*100:+.3f}%' for x in moves]+[f'{rsi:.1f}',f'{df.volume.iloc[-1]/max(df.volume.iloc[-21:-1].mean(),1e-12):.2f}x']}),hide_index=True)
        with s:
            st.metric('Minute volatility',f'{sigma*100:.3f}%')
            if target and p is not None:
                st.metric('Model UP estimate',f'{p:.1%}'); st.metric('Model DOWN estimate',f'{1-p:.1%}')
                st.caption('Zero-drift normal log-return model; assumes constant volatility and independent increments. Not calibrated odds.')
            else: st.info('Enter the current target; nonzero volatility is required.')
        if target and p is not None:
            st.metric('Distance to target',f'${price-target:+,.2f}')
            agreement=(projected>=target)==(p>=.5)
            st.write('Model directions: '+('Agree' if agreement else 'Disagree'))
            if not agreement or abs(score)<4 or abs(p-.5)<.1 or seconds<60: st.warning('Uncertain signal; observation only.')
        chart=pd.DataFrame({'BTC':c,'EMA 9':e9,'EMA 21':e21}).tail(120)
        if target: chart['Target']=target
        st.line_chart(chart)
        st.caption('Updated '+now.strftime('%H:%M:%S UTC')+' • Coinbase differs from Chainlink settlement. Verify actual contract rules. Target resets each hour.')
    dashboard()
