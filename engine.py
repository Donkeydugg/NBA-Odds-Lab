"""Read-only NBA prop research. No account login, wagering, or automated betting."""
import math, re, unicodedata
from datetime import datetime
import pandas as pd
import requests

BASE = 'https://api.the-odds-api.com/v4/sports/basketball_nba'

def api_get(path, key, **params):
    try:
        r = requests.get(BASE + path, params={'apiKey':key, **params}, timeout=25)
    except requests.RequestException:
        raise RuntimeError('Odds API network request failed.') from None
    if not r.ok:
        raise RuntimeError(f'Odds API HTTP {r.status_code}. Check key, quota, or access.')
    return r.json(), r.headers.get('x-requests-remaining','unknown')

def normalize(name):
    s = unicodedata.normalize('NFKD', str(name).casefold())
    s = ''.join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r'[^a-z0-9]', '', s)
    return s

def min_points(outcome):
    # Over 14.5 = 15+. Integer Over lines may push; exclude them.
    n = str(outcome.get('name','')).strip().lower()
    p = outcome.get('point')
    if n == 'over' and isinstance(p,(float,int)) and p >= 0 and p % 1 == .5:
        return math.ceil(p)
    m = re.fullmatch(r'(\d+)\s*\+', n)
    if m: return int(m.group(1))
    return None

def extract(event):
    rows=[]
    for b in event.get('bookmakers',[]):
        if b.get('key') != 'fanduel': continue
        for m in b.get('markets',[]):
            if m.get('key') not in ('player_points','player_points_alternate'): continue
            for o in m.get('outcomes',[]):
                target = min_points(o)
                if target is None or not o.get('description') or not isinstance(o.get('price'),(int,float)) or abs(o['price'])<100: continue
                rows.append(dict(player=o['description'], target=target, odds=o['price'], market=m['key'], updated=m.get('last_update', b.get('last_update','')), event_id=event['id'], matchup=f"{event['away_team']} @ {event['home_team']}", start=event['commence_time']))
    return rows

def clean_logs(df, before):
    needed={'PLAYER_NAME','GAME_DATE','PTS'}
    if not needed.issubset(df.columns): raise ValueError('Logs require PLAYER_NAME, GAME_DATE, PTS columns.')
    df=df.copy()
    df['GAME_DATE']=pd.to_datetime(df.GAME_DATE,errors='coerce',format='mixed',utc=True).dt.date
    df['PTS']=pd.to_numeric(df.PTS,errors='coerce')
    df=df.dropna(subset=['PLAYER_NAME','GAME_DATE','PTS'])
    df=df[(df.GAME_DATE < before)&(df.PTS>=0)]
    if 'MIN' in df:
        mins=pd.to_numeric(df.MIN,errors='coerce')
        df=df[~(mins==0)]
    df['key']=df.PLAYER_NAME.map(normalize)
    dedup=['key','GAME_ID'] if 'GAME_ID' in df else ['key','GAME_DATE']
    return df.drop_duplicates(dedup).sort_values('GAME_DATE',ascending=False)

def wilson(k,n):
    if not n:return 0.0
    z=1.96; p=k/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)

def analyze(rows, logs, gap=5, min_games=10, excluded=(), closest=False, max_age=30, now=None):
    excluded={normalize(x) for x in excluded}; groups={k:g for k,g in logs.groupby('key')}
    now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    results=[]; unmatched=set(); stale=0
    for row in rows:
        key=normalize(row['player']); g=groups.get(key)
        if key in excluded: continue
        if g is None or len(g)<min_games: unmatched.add(row['player']); continue
        if 'PLAYER_ID' in g and g.PLAYER_ID.nunique()>1: unmatched.add(row['player']);continue
        ppg=g.PTS.mean(); target=row['target']
        if target > ppg-gap+1e-9: continue
        ts=pd.to_datetime(row['updated'],utc=True,errors='coerce')
        if pd.isna(ts) or (now-ts).total_seconds()>max_age*60 or (ts-now).total_seconds()>120: stale+=1;continue
        hits=int((g.PTS>=target).sum()); recent=g.head(10); recent_hits=int((recent.PTS>=target).sum()); odds=row['odds']
        implied=abs(odds)/(abs(odds)+100) if odds<0 else 100/(odds+100)
        results.append({**row,'ppg':round(ppg,2),'gap':round(ppg-target,2),'games':len(g),'hits':hits,'season_hit':hits/len(g),'recent_hits':recent_hits,'recent_games':len(recent),'recent_hit':recent_hits/len(recent),'lower_bound':wilson(hits,len(g)),'implied':implied,'key':key,'last_game':str(g.GAME_DATE.max())})
    if not results:return pd.DataFrame(),sorted(unmatched),stale
    out=pd.DataFrame(results)
    # One market per player, avoid counting alternate lines as distinct legs.
    order=['gap','lower_bound','recent_hit','implied'] if closest else ['lower_bound','recent_hit','implied','gap']
    asc=[True,False,False,False] if closest else [False,False,False,False]
    out=out.sort_values(order,ascending=asc).drop_duplicates('key')
    return out.sort_values(['lower_bound','recent_hit','implied'],ascending=False).reset_index(drop=True),sorted(unmatched),stale
