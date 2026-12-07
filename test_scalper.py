"""Offline targeted regression checks; no network or Streamlit required."""
import ast, math, time, json, threading
from collections import deque
from pathlib import Path
import numpy as np

def load():
    tree=ast.parse(Path(__file__).with_name('app.py').read_text())
    names={'price_features58','trend_legs60','StreamingBooks'}
    selected=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names]
    ns=dict(np=np,math=math,time=time,json=json,threading=threading,deque=deque,MIN_TREND_MOVE=.10,MIN_TREND_SECONDS=7.)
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
