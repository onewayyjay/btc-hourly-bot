"""Offline targeted regression checks; no network or Streamlit required."""
import ast, math, time, json, threading
from collections import deque
from pathlib import Path
import numpy as np

def load():
    tree=ast.parse(Path(__file__).with_name('app.py').read_text())
    names={'price_features58','trend_legs60','StreamingBooks','trend_duration','structural_gate','price_prediction58','lifecycle_path'}
    selected=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names]
    ns=dict(np=np,math=math,time=time,json=json,threading=threading,deque=deque,MIN_TREND_MOVE=.10,MIN_TREND_SECONDS=7.,TREND_MINUTES_SECONDS={5:7,15:45,60:120})
    exec(compile(ast.Module(body=selected,type_ignores=[]),'app.py','exec'),ns)
    return ns
N=load()
def row(now,age=0,skew=0):
    b={'bid':.49,'ask':.51,'bs':100,'az':100,'ts':now-age,'source':'WebSocket'}
    return ({'end':now+100},{'up':b,'down':dict(b,ts=now-age-skew)},[(now-age-i*.5,None,.5,.5) for i in range(40,-1,-1)])
def test_fresh(): assert N['price_features58'](row(100),5,100) is not None
def test_stale(): assert N['price_features58'](row(100,4),5,100) is None
def test_skew(): assert N['price_features58'](row(100,0,2.5),5,100) is None
def test_duplicate_time():
    r=row(100); r[2].insert(-1,r[2][-2]); assert N['price_features58'](r,5,100) is None
def test_thresholds():
    def batch(p,t): return {'f':{'p':.4,'stamp':100},'end':200,'visual':[{'due':100+t,'pred':p}]}
    f=N['trend_legs60']; assert f(batch(.5,7)); assert not f(batch(.49,7)); assert not f(batch(.6,6))
def test_bad_delta():
    c=N['StreamingBooks'].__new__(N['StreamingBooks']); c.tokens={'a'}; c.lock=threading.Lock(); c.books={'a':({.4:10},{.6:10},time.time()-1)}; c.flow={}; c.messages=0; c.last_message=0
    c.message(None,json.dumps({'event_type':'price_change','timestamp':time.time()*1000,'price_changes':[{'asset_id':'a','side':'BUY','price':.4,'size':'NaN'}]})); assert c.books['a'][0][.4]==10

def candidate(n,t,side='UP',duration=None):
    h=duration or {5:7,15:45,60:120}[n]
    return {'n':n,'f':{'p':.5,'stamp':t},'end':t+1000,'visual':[{'due':t+h,'pred':.65 if side=='UP' else .35}]}
def test_market_durations():
    for n,h in [(5,7),(15,45),(60,120)]:
        assert N['trend_legs60'](candidate(n,100,duration=h))
        assert not N['trend_legs60'](candidate(n,100,duration=h-1))
def test_structural_confirmation():
    for n,delay in [(15,12),(60,30)]:
        state={}; gate=N['structural_gate']
        def step(t,broad,slow,side='UP',slug='a'):
            return gate(state,n,slug,dict(stamp=t,broad=broad,slow=slow),candidate(n,t,side))
        for t in range(0,delay,3): assert step(t,.001,.001)[0] is None
        assert step(delay,.001,.001)[0] is not None
        assert step(delay+3,.001,-.001)[0] is None and state['primary']=='UP'
        for t in range(delay+6,2*delay+6,3): assert step(t,-.001,-.001,'DOWN')[0] is None
        assert step(2*delay+6,-.001,-.001,'DOWN')[0] is not None
        assert state['primary']=='DOWN'
        assert step(2*delay+9,-.001,-.001,'DOWN','b')[0] is None
        assert state['primary'] is None

def test_duplicate_does_not_confirm():
    state={}; gate=N['structural_gate']; f=dict(stamp=10,broad=.001,slow=.001)
    for _ in range(100): assert gate(state,15,'a',f,candidate(15,10))[0] is None
    assert gate(state,15,'a',None,None)[0] is None

def test_long_warmup():
    assert N['price_features58'](row(100),15,100) is None
    assert N['price_features58'](row(100),60,100) is None
    for n,seconds in [(15,60),(60,150)]:
        r=row(1000); r[2][:]=[(1000-i,None,.6-i*.001,.4+i*.001) for i in range(seconds,-1,-1)]
        f=N['price_features58'](r,n,1000); assert f and f['broad']>0

def test_structural_drift():
    f=dict(p=.5,velocity=-.005,slow=.001,broad=.001,settle=.5,pressure=0,vol=.001,stamp=100,verified=False)
    for n,h in [(15,90),(60,240)]: assert N['price_prediction58'](f,h,[],n)[0]>.5


def lifecycle_batch(n=15):
    return dict(n=n,f=dict(stamp=100,p=.4),end=1000,visual=[dict(due=145,pred=.51),dict(due=190,pred=.65),dict(due=235,pred=.50)])
def test_lifecycle_extension_and_reversal():
    legs=N['lifecycle_path'](lifecycle_batch(),100)
    assert len(legs)==2 and legs[0]['side']=='UP' and legs[1]['side']=='DOWN'
    assert len(legs[0]['targets'])==2 and legs[0]['targets'][1]['price']==.65
    assert legs[0]['targets'][0]['window']==(900,855)
def test_lifecycle_stale_expiry():
    assert not N['lifecycle_path'](lifecycle_batch(),100,True)
    assert not N['lifecycle_path'](lifecycle_batch(),235)
def test_lifecycle_no_invented_reversal():
    b=lifecycle_batch(); b['visual'].pop(); legs=N['lifecycle_path'](b,100)
    assert len(legs)==1 and legs[0]['boundary']
def test_lifecycle_respects_duration():
    assert not N['lifecycle_path'](lifecycle_batch(60),100)
