import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, brier_score_loss

st.set_page_config(page_title='BTC Hourly Hybrid V3', layout='centered')
BASE='https://api.exchange.coinbase.com/products/BTC-USD'

@st.cache_data(ttl=60)
def candles():
    end=pd.Timestamp.now(tz='UTC').floor('5min')
    rows=[]
    for i in range(15):
        b=end-pd.Timedelta(minutes=5*290*i); a=b-pd.Timedelta(minutes=5*290)
        r=requests.get(BASE+'/candles',params={'start':a.isoformat(),'end':b.isoformat(),'granularity':300},timeout=15)
        r.raise_for_status(); rows.extend(r.json()); time.sleep(.15)
    d=pd.DataFrame(rows,columns=['time','low','high','open','close','volume']).drop_duplicates('time')
    d.index=pd.to_datetime(d.pop('time'),unit='s',utc=True)
    d=d.sort_index().loc[lambda x:x.index<end].asfreq('5min')
    # Use completed bars only; index denotes closing time.
    d.index+=pd.Timedelta(minutes=5)
    return d

def features(d):
    c=d.close; r=np.log(c).diff(); delta=c.diff(); gain=delta.clip(lower=0).rolling(14).mean(); loss=(-delta.clip(upper=0)).rolling(14).mean()
    f=pd.DataFrame(index=d.index)
    f['r5']=r; f['r15']=np.log(c/c.shift(3)); f['r30']=np.log(c/c.shift(6)); f['r60']=np.log(c/c.shift(12))
    f['ema']=c.ewm(span=6).mean()/c.ewm(span=18).mean()-1
    f['rsi']=(gain/(gain+loss).replace(0,np.nan)).fillna(.5)
    f['volume']=np.log((d.volume+1)/(d.volume.rolling(24).mean()+1))
    f['vol']=r.rolling(24).std(); f['range']=(d.high-d.low)/c
    # All trend features use only completed bars at or before the prediction.
    ema9=c.ewm(span=9,adjust=False).mean(); ema21=c.ewm(span=21,adjust=False).mean(); ema50=c.ewm(span=50,adjust=False).mean()
    tr=pd.concat([d.high-d.low,(d.high-c.shift()).abs(),(d.low-c.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    up=d.high.diff(); down=-d.low.diff()
    plus=100*up.where((up>down)&(up>0),0).ewm(alpha=1/14,adjust=False).mean()/atr.replace(0,np.nan)
    minus=100*down.where((down>up)&(down>0),0).ewm(alpha=1/14,adjust=False).mean()/atr.replace(0,np.nan)
    dx=100*(plus-minus).abs()/(plus+minus).replace(0,np.nan)
    f['adx']=dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    f['di_balance']=(plus-minus)/100
    f['ema9_21']=ema9/ema21-1; f['ema21_50']=ema21/ema50-1
    f['ema_slope']=ema21/ema21.shift(6)-1
    typical=(d.high+d.low+c)/3
    vwap=(typical*d.volume).rolling(12).sum()/d.volume.rolling(12).sum().replace(0,np.nan)
    f['vwap_gap']=c/vwap-1
    f['high_shift']=d.high.rolling(6).max()/d.high.shift(6).rolling(6).max()-1
    f['low_shift']=d.low.rolling(6).min()/d.low.shift(6).rolling(6).min()-1
    f['efficiency']=(c-c.shift(12)).abs()/c.diff().abs().rolling(12).sum().replace(0,np.nan)
    # Standard recursive Supertrend bands, using trailing ATR.
    mid=(d.high+d.low)/2; upper=(mid+3*atr).to_numpy(copy=True); lower=(mid-3*atr).to_numpy(copy=True); close=c.to_numpy(); direction=np.full(len(c),np.nan); line=np.full(len(c),np.nan)
    for i in range(len(c)):
        if not np.isfinite(upper[i]+lower[i]+close[i]): continue
        if i==0 or not np.isfinite(direction[i-1]+close[i-1]):
            direction[i]=1 if close[i]>=mid.iloc[i] else -1
        else:
            if close[i-1]<=upper[i-1]: upper[i]=min(upper[i],upper[i-1])
            if close[i-1]>=lower[i-1]: lower[i]=max(lower[i],lower[i-1])
            direction[i]=1 if close[i]>upper[i-1] else -1 if close[i]<lower[i-1] else direction[i-1]
        line[i]=lower[i] if direction[i]>0 else upper[i]
    f['supertrend']=direction; f['super_gap']=(close-line)/close
    return f

M=['r5','r15','r30','r60','ema','rsi','volume']
S=['distance','vol','range','remaining']
T=['adx','di_balance','ema9_21','ema21_50','ema_slope','vwap_gap','high_shift','low_shift','efficiency','supertrend','super_gap','remaining']
ALL=list(dict.fromkeys(M+S+T))

def dataset(d):
    f=features(d); c=d.close
    # Historical hourly contracts: opening reference is the completed close at the hour.
    hour=f.index.floor('h'); start=c.reindex(hour).to_numpy()
    finish=c.reindex(hour+pd.Timedelta(hours=1)).to_numpy()
    f['distance']=np.log(c/start); f['remaining']=(60-f.index.minute)/60
    f['target']=np.where(np.isfinite(finish), (finish>=start).astype(float),np.nan)
    f['target']=f.target.where(np.isfinite(start)); f['end']=hour+pd.Timedelta(hours=1)
    f['future_up']=np.where(np.isfinite(finish), (finish>c.to_numpy()).astype(float),np.nan)
    return f.replace([np.inf,-np.inf],np.nan)

def fit_predict(train,test):
    ps=[]; models=[]
    for cols in (M,S,T):
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        model.fit(train[cols],train.target.astype(int)); ps.append(model.predict_proba(test[cols])[:,1]); models.append(model)
    return ps,models

def adaptive_weight(frame):
    # Experimental rule fixed before evaluation; not fitted to the holdout.
    remaining = np.asarray(frame['remaining'], dtype=float) * 60
    base = np.interp(remaining, [0, 5, 15, 30, 45, 60], [.90, .85, .75, .70, .60, .55])
    strength = np.abs(np.asarray(frame['r30'])) / np.maximum(np.asarray(frame['vol']) * np.sqrt(6), 1e-8)
    trend = (np.sign(frame['r15']) == np.sign(frame['r30'])) & (np.sign(frame['r30']) == np.sign(frame['r60']))
    # Strong aligned moves favor momentum; weak or conflicting trends favor statistics.
    adjustment = np.where((strength >= 1.5) & trend, -.10, np.where((strength < .6) | ~trend, .08, 0.))
    # Reduce regime adjustment close to settlement.
    weight = np.clip(base + adjustment * np.minimum(remaining / 15, 1), .45, .95)
    return weight, np.where((strength >= 1.5) & trend, 'Strong trend', np.where((strength < .6) | ~trend, 'Choppy / mixed', 'Moderate trend'))

def triple_weights(frame):
    remaining=frame.remaining.to_numpy()*60
    stat=np.interp(remaining,[0,5,15,30,45,60],[.90,.85,.75,.65,.60,.60])
    strong=(frame.adx.to_numpy()>=25)&(frame.efficiency.to_numpy()>=.35)&(np.sign(frame.ema9_21)==np.sign(frame.ema21_50))
    chop=(frame.adx.to_numpy()<20)|(frame.efficiency.to_numpy()<.20)
    scale=np.minimum(remaining/15,1)
    stat=np.clip(stat+np.where(strong,-.20,np.where(chop,.20,0))*scale,.40,.95)
    trend_share=np.where(strong,.60,.50)
    trend=(1-stat)*trend_share; momentum=1-stat-trend
    return np.column_stack([momentum,stat,trend]),np.where(strong,'Strong trend',np.where(chop,'Choppy','Mixed'))

def continuation_model(train, test):
    # Distinct auxiliary forecast: price at expiration versus snapshot price.
    a=train.dropna(subset=T+['future_up'])
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    model.fit(a[T],a.future_up.astype(int))
    return model.predict_proba(test[T])[:,1]

st.title('BTC · 1-hour hybrid predictor V3')
st.caption('Coinbase BTC-USD proxy • completed 5-minute bars • prediction only')
if st.button('Refresh market data'): st.cache_data.clear()
try:
    d=candles(); response=requests.get(BASE+'/ticker',timeout=10); response.raise_for_status(); spot=float(response.json()['price'])
    f=dataset(d); now=pd.Timestamp.now(tz='UTC'); start=now.floor('h'); end=start+pd.Timedelta(hours=1)
    if f.index[-1] < now.floor('5min') or f.index[-1].floor('h')!=start: raise ValueError('Latest completed candle is stale or missing.')
    ref=float(d.close.get(start,np.nan))
    if not np.isfinite(ref): raise ValueError('Hourly opening reference unavailable.')
    target=st.number_input('Contract opening / price to beat (USD)',min_value=1.,value=ref,step=1.,format='%.2f',key='v3_'+str(start))
    st.caption('Default is Coinbase hourly opening proxy. Enter the exact contract reference if different.')
    train=f.dropna(subset=ALL+['target']); train=train[train.end<=f.index[-1]]
    cut=train.index[int(len(train)*.75)].floor('h'); a=train[train.end<=cut]; b=train[train.index>=cut]
    if len(a)<100 or len(b)<50: raise ValueError('Insufficient historical data.')
    p,_=fit_predict(a,b); old_w,_=adaptive_weight(b); v2=(1-old_w)*p[0]+old_w*p[1]
    weights,regimes=triple_weights(b); blend=(weights*np.column_stack(p)).sum(axis=1)
    future=continuation_model(a,b)
    latest=f.iloc[[-1]].copy(); latest['distance']=np.log(float(d.close.iloc[-1])/target)
    # Match training: forecast at last completed 5-minute snapshot, not at live tick.
    if latest[ALL].isna().any().any(): raise ValueError('Recent candle data has gaps.')
    live_p,_=fit_predict(train,latest); pm,ps,pt=[float(x[0]) for x in live_p]
    ww,regime=triple_weights(latest); wm,w,wt=ww[0]; ph=float(ww[0]@np.array([pm,ps,pt]))
    future_up=float(continuation_model(train,latest)[0])
    st.metric('Current Coinbase BTC price',f'${spot:,.2f}'); st.write(f'Price to beat: ${target:,.2f} · Minutes remaining: {(end-now).total_seconds()/60:.1f}')
    st.write(f'Contract ends: {end.tz_convert("America/New_York"):%I:%M %p ET}')
    st.write(f'**Adaptive weights:** {w:.0%} statistical / {wm:.0%} momentum / {wt:.0%} trend · {regime[0]}')
    st.caption(f'Prediction snapshot: {latest.index[0].isoformat()} · ${d.close.iloc[-1]:,.2f}. Live price above is display only; model updates on completed candles.')
    st.caption('Experimental weighting: time remaining and volatility-normalized trend strength.')
    for name,pv in [('Momentum model',pm),('Statistical model',ps),('Predictive trend model',pt),('Triple hybrid model',ph)]:
        st.write(f'**{name}:** {pv:.1%} UP / {1-pv:.1%} DOWN'); st.progress(float(pv))
    st.subheader('Prediction: '+('UP' if ph>=.5 else 'DOWN'))
    st.write('Model agreement: '+('All three agree' if (pm>=.5)==(ps>=.5)==(pt>=.5) else 'Mixed'))
    st.write(f'**Trend forecast from snapshot to expiration:** {future_up:.1%} chance of a higher price (raw estimate).')
    direction=float(latest.ema9_21.iloc[0]); continuation=future_up if direction>0 else 1-future_up
    if abs(direction)>1e-8 and regime[0]!='Choppy':
        st.write(f'Estimated directional continuation: {continuation:.1%} · '+('Bullish' if direction>0 else 'Bearish')+' current EMA direction')
        if continuation<.45: st.warning('Potential reversal / weakening direction; not a guaranteed reversal.')
    else: st.caption('Choppy or flat direction: continuation label suppressed.')
    if not ((pm>=.5)==(ps>=.5)==(pt>=.5)) or abs(ph-.5)<.10: st.warning('Weak or conflicting signal — lower confidence; no validated trade signal.')
    st.caption('Raw model estimates, not calibrated probabilities. All prediction features use completed candles to match historical testing.')
    st.subheader('Historical holdout test')
    results=[]
    candidates={'Momentum':p[0], 'Statistical':p[1], **{f'{int(wt*100)}/{100-int(wt*100)} statistical/momentum':wt*p[1]+(1-wt)*p[0] for wt in (.5,.6,.7,.8,.9)}, 'Adaptive V2':v2, 'Trend predictor':p[2], '60/20/20 triple':.6*p[1]+.2*p[0]+.2*p[2], 'Adaptive V3':blend, '50% probability baseline':np.full(len(b),.5)}
    for name,v in candidates.items():
        results.append({'Model':name,'Accuracy':accuracy_score(b.target,v>=.5),'Brier loss':brier_score_loss(b.target,v)})
    scores=pd.DataFrame(results).sort_values('Brier loss')
    st.dataframe(scores.style.format({'Accuracy':'{:.1%}','Brier loss':'{:.4f}'}),hide_index=True)
    st.caption(f'{len(b)} five-minute snapshots across {b.end.nunique()} hourly contracts; snapshots within an hour are correlated. Chronological holdout; no future labels in training. Lower Brier loss is better. Weights are experimental, not selected or validated on an independent final test.')
    history=pd.DataFrame({'Time UTC':b.index,'Regime':regimes,'Minutes left':b.remaining.to_numpy()*60,'Statistical weight':weights[:,1],'Momentum weight':weights[:,0],'Trend weight':weights[:,2],'UP probability':blend,'Prediction':np.where(blend>=.5,'UP','DOWN'),'Actual':np.where(b.target.to_numpy()==1,'UP','DOWN'),'Correct':(blend>=.5)==b.target.to_numpy()})
    st.subheader('Trend continuation forecast test')
    valid=b.future_up.notna().to_numpy()
    st.write(f'Future price direction accuracy: {accuracy_score(b.future_up[valid],future[valid]>=.5):.1%} · Brier loss: {brier_score_loss(b.future_up[valid],future[valid]):.4f}')
    st.caption('Auxiliary forecast compares expiration price with snapshot close; separate from the contract opening reference. Flat outcomes count as not higher.')
    st.subheader('Historical performance by market regime')
    summary=history.groupby('Regime').agg(Snapshots=('Correct','size'),Accuracy=('Correct','mean')).reset_index()
    st.dataframe(summary.style.format({'Accuracy':'{:.1%}'}),hide_index=True)
    st.subheader('Historical prediction tracker')
    st.caption('Out-of-sample historical predictions, not a record of live trades or Polymarket settlement.')
    st.dataframe(history.tail(100).iloc[::-1],hide_index=True)
    st.download_button('Download historical prediction log',history.to_csv(index=False),'btc_v3_history.csv','text/csv')
    st.subheader('Live session prediction log')
    if 'v3_live_log' not in st.session_state: st.session_state.v3_live_log=[]
    if st.button('Record current prediction'):
        st.session_state.v3_live_log.append({'Time UTC':now.isoformat(),'Expiry UTC':end.isoformat(),'Reference USD':target,'UP probability':ph,'Statistical weight':w,'Momentum weight':wm,'Trend weight':wt,'Prediction':'UP' if ph>=.5 else 'DOWN','Regime':str(regime[0])})
    if st.session_state.v3_live_log:
        live=pd.DataFrame(st.session_state.v3_live_log)
        closes=[d.close.get(pd.Timestamp(t),np.nan) for t in live['Expiry UTC']]
        live['Coinbase outcome proxy']=np.where(np.isfinite(closes),np.where(np.asarray(closes)>=live['Reference USD'],'UP','DOWN'),'Pending / unavailable')
        live['Result']=np.where(live['Coinbase outcome proxy']=='Pending / unavailable','Pending / unavailable',np.where(live['Prediction']==live['Coinbase outcome proxy'],'Correct','Incorrect'))
        st.dataframe(live,hide_index=True)
        st.download_button('Export live session log',live.to_csv(index=False),'btc_v3_live_log.csv','text/csv')
    st.caption('Live records are session-only. Export before closing the app. Outcomes are Coinbase proxies, not official settlement.')
    st.line_chart(d.close.tail(144)); st.warning('Coinbase is not necessarily the settlement feed. No profitability or accuracy guarantee. Research only; no automated orders.')
except Exception as e:
    st.error(f'Unable to calculate a prediction: {e}'); st.stop()
