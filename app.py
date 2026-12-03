"""NBA Odds Lab v3. Research only; no account access or bet placement."""
import math
from html import escape
import unicodedata
from datetime import datetime, timedelta, timezone
from io import BytesIO
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE = 'https://api.the-odds-api.com/v4/sports/basketball_nba'
STATS = 'https://basketball-data.billmill.org/nba/stats'
ESPN = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba'
ET = ZoneInfo('America/New_York')
MARKETS = 'player_points,player_points_alternate'
LEVELS = tuple(range(10, 65, 5))


def key_name(value):
    s = unicodedata.normalize('NFKD', str(value)).casefold()
    return ''.join(c for c in s if c.isalnum() and not unicodedata.combining(c))


def team_key(value):
    s = key_name(value)
    aliases = {'losangelesclippers':'laclippers', 'nyknicks':'newyorkknicks',
               'losangeleslakers':'losangeleslakers'}
    return aliases.get(s, s)


def abbrev(value):
    s = str(value).upper()
    return {'GS':'GSW','NO':'NOP','NY':'NYK','SA':'SAS','PHO':'PHX',
            'BKN':'BKN','BRK':'BKN','UTH':'UTA','UTAH':'UTA','WSH':'WAS'}.get(s,s)


def get_json(url, params=None, headers=None):
    try:
        r = requests.get(url, params=params, headers=headers, timeout=(7, 25))
        if not r.ok:
            raise RuntimeError(f'HTTP {r.status_code}')
        return r.json()
    except requests.RequestException:
        raise RuntimeError('Network connection failed') from None
    except ValueError:
        raise RuntimeError('Invalid provider response') from None


def implied(price):
    return abs(price)/(abs(price)+100) if price < 0 else 100/(price+100)


def parse_odds(event, payload):
    rows = []
    for book in payload.get('bookmakers', []):
        if book.get('key') != 'fanduel':
            continue
        for market in book.get('markets', []):
            if market.get('key') not in MARKETS.split(','):
                continue
            for item in market.get('outcomes', []):
                if str(item.get('name','')).lower() != 'over' or not item.get('description'):
                    continue
                try:
                    line, price = float(item['point']), float(item['price'])
                    if not math.isfinite(line) or not math.isfinite(price) or abs(price)<100 or line<0:
                        continue
                    # Only half-point lines represent exact X+ milestones without pushes.
                    target = math.floor(line)+1
                    if abs(line-(target-.5))>1e-8 or target not in LEVELS:
                        continue
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                rows.append(dict(Player=item['description'], Key=key_name(item['description']),
                                 Required=target, Odds=int(price), Market=implied(price),
                                 Event=str(event['id']), Home=event['home_team'], Away=event['away_team'],
                                 Start=event['commence_time'], Updated=market.get('last_update'),
                                 Kind=market['key']))
    return rows


@st.cache_data(ttl=180, show_spinner=False, max_entries=32)
def odds_data(api_key):
    now = datetime.now(timezone.utc)
    fmt = '%Y-%m-%dT%H:%M:%SZ'
    events = get_json(BASE+'/events', {'apiKey':api_key,'commenceTimeFrom':now.strftime(fmt),
                         'commenceTimeTo':(now+timedelta(hours=24)).strftime(fmt)})
    rows, failures = [], []
    for event in events:
        try:
            data = get_json(BASE+f'/events/{event["id"]}/odds', {'apiKey':api_key,
                            'bookmakers':'fanduel','markets':MARKETS,'oddsFormat':'american'})
            rows.extend(parse_odds(event,data))
        except RuntimeError as e:
            failures.append(f'{event.get("away_team")} @ {event.get("home_team")}: {e}')
            if 'HTTP 401' in str(e) or 'HTTP 429' in str(e):
                break
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values('Odds',ascending=False).drop_duplicates(['Key','Event','Required'])
    return df, failures, datetime.now(timezone.utc).isoformat()


def season_year():
    now = datetime.now(ET)
    return now.year+int(now.month>=10)


def load_table(table, year, columns):
    try:
        r = requests.get(f'{STATS}/{table}/season={year}/data.parquet', timeout=(8,40))
        if not r.ok:
            raise RuntimeError(f'{table}: HTTP {r.status_code}')
        return pd.read_parquet(BytesIO(r.content),columns=columns,engine='pyarrow')
    except requests.RequestException:
        raise RuntimeError(f'{table}: network connection failed') from None


@st.cache_data(ttl=1800,show_spinner=False,max_entries=4)
def history_data(year):
    specs = {
        'player_game_logs':['player_id','team_id','game_id','game_date','pts','min','opp_team_id'],
        'player_seasons':['player_id','name'],
        'team_game_logs':['team_id','game_id','game_date','def_rating'],
        'team_seasons':['team_id','full_name','nba_abbrev','is_nba'],
        'games':['game_id','game_type'],
    }
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {k:pool.submit(load_table,k,year,v) for k,v in specs.items()}
        tables = {k:f.result() for k,f in futures.items()}
    games = set(tables['games'].loc[tables['games'].game_type.eq('regular_season'),'game_id'].astype(str))
    logs = tables['player_game_logs'].copy()
    defense = tables['team_game_logs'].copy()
    for frame in (logs,defense):
        frame['game_id'] = frame.game_id.astype(str)
        frame['team_id'] = frame.team_id.astype(str)
        frame['game_date'] = pd.to_datetime(frame.game_date,errors='coerce').dt.normalize()
    logs['player_id'] = logs.player_id.astype(str)
    logs['opp_team_id'] = logs.opp_team_id.astype(str)
    for c in ('pts','min'):
        logs[c] = pd.to_numeric(logs[c],errors='coerce')
    defense['def_rating'] = pd.to_numeric(defense.def_rating,errors='coerce')
    # Exclude today's games to prevent partially completed games entering forecasts.
    cutoff = pd.Timestamp(datetime.now(ET).date())
    logs = logs.loc[logs.game_id.isin(games)&logs.game_date.lt(cutoff)&logs['min'].gt(0)].dropna(subset=['pts','game_date'])
    logs = logs.sort_values('game_date').drop_duplicates(['player_id','game_id'])
    defense = defense.loc[defense.game_id.isin(games)&defense.game_date.lt(cutoff)&defense.def_rating.gt(0)].drop_duplicates(['team_id','game_id'])
    names = tables['player_seasons'].dropna(subset=['name']).copy()
    names['player_id'] = names.player_id.astype(str)
    names['Key'] = names.name.map(key_name)
    teams = tables['team_seasons'].loc[tables['team_seasons'].is_nba.eq(True)].copy()
    teams['team_id'] = teams.team_id.astype(str)
    teams['Code'] = teams.nba_abbrev.map(abbrev)
    if logs.empty or defense.empty:
        raise RuntimeError('No completed regular-season history available.')
    return logs, defense, names, teams


def defense_context(defense, date=None):
    d = defense if date is None else defense.loc[defense.game_date.lt(date)]
    summary = d.groupby('team_id').def_rating.agg(['mean','count'])
    valid = summary.loc[summary['count'].ge(5),'mean']
    return valid.to_dict(), valid.rank(method='min',ascending=True).astype(int).to_dict(), float(valid.mean()) if len(valid) else 110.0


def score_probability(points, target, opponent_rating=None, league_rating=None):
    """A transparent recency-weighted, smoothed empirical model; not calibrated."""
    a = np.asarray(points,dtype=float)
    if len(a)<10:
        return None
    # Modest matchup adjustment; lower defensive rating is tougher.
    ratio = 1.0
    if opponent_rating is not None and league_rating and league_rating>0:
        ratio = float(np.clip(opponent_rating/league_rating,0.95,1.05))
    # Smooth between nearby integer scoring outcomes for fractional adjustments.
    threshold = target/ratio
    low, high = math.floor(threshold), math.ceil(threshold)
    def rate(k):
        hits = a>=k
        return .5*(hits.sum()+1)/(len(a)+2)+.3*(hits[-10:].sum()+1)/12+.2*(hits[-5:].sum()+1)/7
    weight = threshold-low
    return float(np.clip((1-weight)*rate(low)+weight*rate(high),.01,.99))


@st.cache_data(ttl=180,show_spinner=False)
def injury_feed():
    data = get_json(ESPN+'/injuries')
    groups = data.get('injuries')
    if not isinstance(groups,list) or not groups:
        raise RuntimeError('Injury feed did not provide team reports')
    listed, covered = {}, set()
    for g in groups:
        team = g.get('team') or g
        code = abbrev(team.get('abbreviation',''))
        if code:
            covered.add(code)
        label = team.get('displayName') or g.get('displayName')
        if label:
            covered.add(team_key(label))
        entries = g.get('injuries',[])
        for entry in entries:
            athlete = entry.get('athlete') or {}
            name = athlete.get('displayName') or athlete.get('fullName')
            if name:
                status = entry.get('status') or 'Status unknown'
                if isinstance(status,dict):
                    status = status.get('name') or status.get('description') or 'Status unknown'
                athlete_code = abbrev((athlete.get('team') or {}).get('abbreviation','')) or code
                if athlete_code:
                    covered.add(athlete_code)
                entry_key = (athlete_code,key_name(name))
                # Keep a flagged record when duplicate entries conflict.
                if entry_key not in listed or str(status).casefold() not in ('available','active'):
                    listed[entry_key] = str(status)
    if not covered:
        raise RuntimeError('Injury feed team identifiers missing')
    stamp = pd.to_datetime(data.get('timestamp'),utc=True,errors='coerce')
    return listed, covered, stamp.isoformat() if pd.notna(stamp) else None


@st.cache_data(ttl=180,show_spinner=False,max_entries=16)
def lineup_feed(api_key, dates):
    """Optional SportsDataIO live plan. Never infer confirmed from projected."""
    result, errors = {}, []
    for day in dates:
        try:
            games = get_json('https://api.sportsdata.io/v3/nba/projections/json/StartingLineupsByDate/'+day,
                             headers={'Ocp-Apim-Subscription-Key':api_key})
            if not isinstance(games,list):
                raise RuntimeError('Unexpected lineup response')
            for g in games:
                if str(g.get('Status','')).lower() not in ('scheduled','inprogress','final','f/ot'):
                    continue
                home, away = abbrev(g.get('HomeTeam','')),abbrev(g.get('AwayTeam',''))
                for side, code in [('HomeLineup',home),('AwayLineup',away)]:
                    entries = g.get(side) or []
                    confirmed = [p for p in entries if p.get('Starting') is True and p.get('Confirmed') is True]
                    complete = len(confirmed)==5
                    for p in entries:
                        name = key_name(f'{p.get("FirstName", "")} {p.get("LastName", "")}')
                        if not name:
                            continue
                        if complete and p.get('Confirmed') is True and p.get('Starting') is True:
                            status='Confirmed starter'
                        elif complete and p.get('Confirmed') is True and p.get('Starting') is False:
                            status='Confirmed bench'
                        elif p.get('Starting') is True:
                            status='Projected starter'
                        else:
                            status='Unconfirmed'
                        result[(day,home,away,code,name)]=status
        except RuntimeError as e:
            errors.append(f'{day}: {e}')
    return result,errors


def injury_status(listed, covered, code, name, team=''):
    found = listed.get((code,name)) or listed.get(('',name))
    if found:
        return found
    # A listed injury with different team identifier is a possible trade or mapping issue.
    matches = [v for (_,n),v in listed.items() if n==name]
    if matches:
        return 'Review: '+matches[0]
    return 'Not listed (not clearance)' if code in covered or team_key(team) in covered else 'Unknown / team report missing'


def rank_candidates(odds, logs, defense, names, teams, injuries, covered, lineups):
    names = names.loc[~names.Key.duplicated(keep=False)]
    player_map = names.set_index('Key').player_id.to_dict()
    team_map = {team_key(r.full_name):r.team_id for r in teams.itertuples()}
    code_map = teams.set_index('team_id').Code.to_dict()
    name_map = teams.set_index('team_id').full_name.to_dict()
    groups = {p:g.sort_values('game_date') for p,g in logs.groupby('player_id')}
    ratings,ranks,league = defense_context(defense)
    rows = []
    for row in odds.to_dict('records'):
        g = groups.get(player_map.get(row['Key']))
        if g is None or len(g)<10:
            continue
        home,away = team_map.get(team_key(row['Home'])),team_map.get(team_key(row['Away']))
        team = str(g.iloc[-1].team_id)
        if home is None or away is None or team not in (home,away):
            continue # no guessed team or opponent on stale/traded player
        opp = away if team==home else home
        code = code_map.get(team,'')
        a = g.pts.to_numpy(dtype=float)
        k = row['Required']
        day = pd.Timestamp(row['Start']).tz_convert(ET).date().isoformat()
        r = ratings.get(opp)
        probability = score_probability(a,k,r,league)
        lineup = lineups.get((day,code_map.get(home,''),code_map.get(away,''),code,row['Key']),'Unconfirmed')
        rows.append({**row, 'Team':name_map[team],'Opponent':name_map.get(opp,'Unknown'),
                     'PPG':float(a.mean()),'L5':float(a[-5:].mean()),'L10':float(a[-10:].mean()),
                     'Games':len(a),'Minutes10':float(g['min'].tail(10).mean()),
                     'Season hits':int((a>=k).sum()),'Hits5':int((a[-5:]>=k).sum()),'Hits10':int((a[-10:]>=k).sum()),
                     'Margin':float(a.mean()-k),'Defense':r,'Defense rank':ranks.get(opp),
                     'Model':probability,'Injury':injury_status(injuries,covered,code,row['Key'],name_map[team]),
                     'Lineup':lineup,'Last played':g.iloc[-1].game_date.date().isoformat(),
                     'Last scores':', '.join(str(int(v)) for v in a[-10:])})
    return pd.DataFrame(rows)


def select_legs(data, count, margin=5, min_hits=8, min_minutes=20, confirmed_only=False, allow_unknown=False, cap=5):
    if data.empty:
        return data
    d = data.loc[data.Margin.ge(margin)&data.Hits10.ge(min_hits)&data.Minutes10.ge(min_minutes)&data.Model.notna()].copy()
    allowed = ['available','active','not listed (not clearance)']
    if allow_unknown:
        allowed.append('unknown / team report missing')
    d = d.loc[d.Injury.str.casefold().isin(allowed)]
    d = d.loc[d.Lineup.ne('Confirmed bench')]
    if confirmed_only:
        d = d.loc[d.Lineup.eq('Confirmed starter')]
    d = d.sort_values(['Model','Hits10','Market','Required'],ascending=[False,False,False,True])
    picked, players, events = [], set(), {}
    for _,r in d.iterrows():
        if r.Key in players or events.get(r.Event,0)>=cap:
            continue
        picked.append(r)
        players.add(r.Key)
        events[r.Event] = events.get(r.Event,0)+1
        if len(picked)>=count:
            break
    return pd.DataFrame(picked,columns=d.columns)


@st.cache_data(ttl=1800,show_spinner=False,max_entries=4)
def backtest(logs, defense, margin=5):
    """Walk forward: each game's forecast uses only earlier dates, no future lines."""
    dates = sorted(logs.game_date.unique())
    contexts = {pd.Timestamp(d):defense_context(defense,pd.Timestamp(d)) for d in dates}
    records = []
    for _,g in logs.groupby('player_id'):
        g = g.sort_values('game_date').reset_index(drop=True)
        for i in range(10,len(g)):
            row = g.iloc[i]
            prior = g.iloc[:i]
            prior = prior.loc[prior.game_date.lt(row.game_date)]
            if len(prior)<10:
                continue
            a = prior.pts.to_numpy(dtype=float)
            eligible = [k for k in LEVELS if k<=a.mean()-margin]
            if not eligible:
                continue
            # Evaluate a single predeclared milestone per player/game, not best hindsight.
            target=max(eligible)
            ratings,_,league = contexts[pd.Timestamp(row.game_date)]
            p = score_probability(a,target,ratings.get(str(row.opp_team_id)),league)
            y = int(row.pts>=target)
            records.append({'Date':row.game_date,'Target':target,'Probability':p,'Actual':y})
    return pd.DataFrame(records)


# Presentation and session-only research slip. No wagering integration.
CSS = """
<style>
:root { --lab-blue:#0875e1; --lab-navy:#112c51; --lab-border:#d9e3ef; }
[data-testid="stAppViewContainer"] {background:#f1f5fa;}
[data-testid="stHeader"] {background:#112c51;color:white;}
[data-testid="stHeader"] button {color:white;}
[data-testid="stMainBlockContainer"] {max-width:850px;padding:3.65rem 1rem 2rem;}
.lab-header {background:linear-gradient(110deg,#112c51,#064c9f);color:#fff;border-radius:12px;padding:18px 16px 14px;margin-bottom:4px;}
.lab-brand {font-size:22px;font-weight:850;letter-spacing:-.5px;line-height:1.2;}
.lab-sub {font-size:12px;color:#dcecff;margin-top:6px;}
.lab-kicker {font-size:11px;font-weight:800;letter-spacing:1.2px;text-transform:uppercase;color:#a8d6ff;margin-bottom:6px;}
.lab-game {background:#e4eefb;color:#173a68;padding:11px 12px;border-radius:8px;font-weight:750;font-size:14px;}
.lab-player {font-size:15px;font-weight:750;color:#172f50;line-height:1.3;margin:4px 0 2px;overflow-wrap:anywhere;}
.lab-meta {font-size:12px;color:#526a85;line-height:1.4;}
.lab-pill {display:inline-block;border:1px solid #bcd4ef;border-radius:20px;padding:3px 9px;font-size:11px;font-weight:700;color:#145ca3;background:#eaf4ff;}
.lab-slip {background:#112c51;color:white;border-radius:10px;padding:12px 16px;display:flex;justify-content:space-between;align-items:center;gap:10px;}
.lab-slip span {font-size:12px;color:#bed9fa;}
[data-testid="stVerticalBlockBorderWrapper"] {background:white;border-color:#d9e3ef!important;border-radius:10px!important;}
[data-testid="stButton"] button {border-radius:8px;font-weight:700;min-height:43px;white-space:pre-line;}
[data-testid="stButton"] button[kind="secondary"] {border-color:#a9cbf1;color:#075fae;background:#fff;}
[data-testid="stButton"] button[kind="primary"] {background:#0875e1;border-color:#0875e1;color:white;}
[data-testid="stButton"] button:disabled {opacity:.48;}
[data-testid="stRadio"] div[role="radiogroup"] {gap:5px;flex-wrap:wrap;}
[data-testid="stRadio"] label {min-height:38px;}
[data-testid="stMetricValue"] {font-size:1.5rem;}
[data-testid="stExpander"] details {border-color:#d9e3ef;}
@media(max-width:600px) {
 [data-testid="stMainBlockContainer"] {padding:3.4rem .65rem 1.5rem;}
 .lab-header {padding:14px 12px;}
 .lab-brand {font-size:20px;}
 [data-testid="stHorizontalBlock"] {flex-wrap:wrap;gap:.4rem;}
 [data-testid="stMetricValue"] {font-size:1.2rem;}
}
</style>
"""


def secret(name):
    try:
        return str(st.secrets.get(name,''))
    except Exception:
        return ''


def leg_id(row):
    return f'{row["Event"]}|{row["Key"]}|{int(row["Required"])}'


def eligible_rows(data, margin, min_hits, min_minutes, strict, unknown):
    if data.empty:
        return data.copy()
    allowed = ['available','active','not listed (not clearance)']
    if unknown:
        allowed.append('unknown / team report missing')
    ok = (data.Margin.ge(margin)&data.Hits10.ge(min_hits)&data.Minutes10.ge(min_minutes)&data.Model.notna()
          &data.Injury.str.casefold().isin(allowed)&data.Lineup.ne('Confirmed bench'))
    if strict:
        ok &= data.Lineup.eq('Confirmed starter')
    return data.loc[ok].copy()


def toggle_leg(slip, row, eligible, cap):
    """Return a new slip; one milestone per player, cap per event, no unsafe additions."""
    item = leg_id(row)
    if item in slip:
        return [v for v in slip if v != item]
    pool = {leg_id(r):r for _,r in eligible.iterrows()}
    if item not in pool:
        return list(slip)
    out = [v for v in slip if v in pool and pool[v]['Key'] != row['Key']]
    if len(out)>=50 or sum(pool[v]['Event']==row['Event'] for v in out)>=cap:
        return list(slip)
    return out+[item]


def reconcile_slip(slip, eligible, cap):
    pool = {leg_id(r):r for _,r in eligible.iterrows()}
    out=[]
    for v in slip:
        if v in pool and v not in out:
            out=toggle_leg(out,pool[v],eligible,cap)
    return out


def safe_html(text):
    st.markdown(text, unsafe_allow_html=True)


def player_details(r):
    a,b,c=st.columns(3)
    a.metric('Season PPG',f'{r.PPG:.1f}'); b.metric('Last 5',f'{r.L5:.1f}'); c.metric('Last 10',f'{r.L10:.1f}')
    st.write(f'**Hit history:** {r.Hits5}/5 · {r.Hits10}/10 · {r["Season hits"]}/{r.Games} season')
    st.progress(float(r.Hits10)/10)
    st.write(f'**Model estimate:** {r.Model:.1%} · **Book implied:** {r.Market:.1%}')
    st.write(f'**Injury:** {r.Injury}  \n**Lineup:** {r.Lineup}')
    st.caption(f'Last 10 points (oldest first): {r["Last scores"]} · {r.Minutes10:.1f} recent minutes/game · Last played: {r["Last played"]}')
    rank=r['Defense rank']
    st.caption(f'Opponent defense: {r.Defense:.1f} points/100 possessions · rank {int(rank)} (1 = toughest)' if pd.notna(rank) else 'Opponent defense unavailable')
    st.caption(f'Odds update: {r.Updated or "Unknown"}')


def navigate(page):
    st.session_state['lab_nav']=page


def change_leg(row, eligible, cap):
    old=st.session_state.get('lab_slip',[])
    new=toggle_leg(old,row,eligible,cap)
    st.session_state['lab_slip']=new
    if new==old:
        st.session_state['lab_notice']='Not added: check eligibility, event cap or 50-leg limit.'


def render_market(data, eligible, cap):
    search=st.text_input('Search players or teams',placeholder='Player, team or matchup',key='market_search')
    mode=st.radio('Market', ['Player points','Eligible only'],horizontal=True,label_visibility='collapsed',key='market_mode')
    pool=eligible if mode=='Eligible only' else data
    if search.strip():
        pool=pool.loc[(pool.Player+' '+pool.Team+' '+pool.Opponent).str.contains(search.strip(),case=False,regex=False)]
    if pool.empty:
        st.info('No matching lines. Try another search or review filters.')
        return
    games=pool[['Event','Away','Home','Start']].drop_duplicates('Event').sort_values('Start')
    names={r.Event:f'{r.Away} @ {r.Home} · {pd.Timestamp(r.Start).tz_convert(ET).strftime("%a %I:%M %p")}' for r in games.itertuples()}
    event=st.selectbox('Matchup',list(names),format_func=names.get,key='market_event')
    d=pool.loc[pool.Event.eq(event)]
    game=games.loc[games.Event.eq(event)].iloc[0]
    safe_html(f'<div class="lab-game">{escape(game.Away)}<br>at {escape(game.Home)} <span class="lab-meta"> · {escape(pd.Timestamp(game.Start).tz_convert(ET).strftime("%a %I:%M %p ET"))}</span></div>')
    levels=sorted(d.Required.unique().tolist())
    level=st.selectbox('Points milestone',['All']+levels,format_func=lambda x:'All available' if x=='All' else f'{int(x)}+ points',key='market_level')
    if level!='All': d=d.loc[d.Required.eq(level)]
    allowed=set(eligible.apply(leg_id,axis=1)) if not eligible.empty else set()
    active=set(st.session_state.get('lab_slip',[]))
    for team,part in d.groupby('Team',sort=True):
        st.markdown(f'**{team}**')
        for player,lines in part.sort_values(['Player','Required']).groupby('Player',sort=False):
            with st.container(border=True):
                base=lines.iloc[0]
                safe_html(f'<div class="lab-player">{escape(player)}</div><div class="lab-meta">{base.PPG:.1f} PPG · {escape(base.Injury)} · {escape(base.Lineup)}</div>')
                records=[r for _,r in lines.iterrows()]
                for offset in range(0,len(records),3):
                    chunk=records[offset:offset+3]
                    cols=st.columns(len(chunk))
                    for col,r in zip(cols,chunk):
                        item=leg_id(r); selected=item in active
                        with col:
                            st.button(f'{int(r.Required)}+  |  {int(r.Odds):+d}'+(' ✓' if selected else ''),
                                      key='market_'+item,type='primary' if selected else 'secondary',
                                      disabled=item not in allowed and not selected,use_container_width=True,
                                      on_click=change_leg,args=(r,eligible,cap),help=f'{r.Hits10}/10 recent hits; model {r.Model:.1%}. Disabled when filters are not met.')
                with st.expander('Player research'):
                    for _,r in lines.iterrows():
                        st.markdown(f'**{int(r.Required)}+ points**'); player_details(r)
    st.caption('Blue selections are in your research slip. Disabled lines do not meet the current filters.')


def render_slip(eligible, count, cap):
    ids=st.session_state.get('lab_slip',[])
    pool={leg_id(r):r for _,r in eligible.iterrows()}
    rows=[pool[v] for v in ids if v in pool]
    safe_html(f'<div class="lab-slip"><strong>Research slip</strong><span>{len(rows)} / {int(count)} target legs</span></div>')
    if not rows:
        st.info('Your slip is empty. Select a market line or use the builder.')
        st.button('Browse NBA games',on_click=navigate,args=('Games',),use_container_width=True)
        return
    if len(rows)<10: st.info('Fewer than 10 selections. Add more eligible players to reach your requested minimum.')
    if len(rows)!=count: st.caption('This is a custom or partial research list, not a full target-size scenario.')
    a,b=st.columns(2)
    a.metric('Model product*',f'{np.prod([r.Model for r in rows]):.2%}')
    b.metric('Book product*',f'{np.prod([r.Market for r in rows]):.2%}')
    st.caption('*Independence scenarios, not actual parlay odds or calibrated winning probabilities. Same-game selections may be correlated.')
    df=pd.DataFrame(rows)
    text=[]
    for team,part in df.sort_values(['Team','Player']).groupby('Team',sort=False):
        st.markdown(f'**{team}**'); text.append(team.upper())
        for _,r in part.iterrows():
            item=leg_id(r)
            with st.container(border=True):
                safe_html(f'<div class="lab-player">{escape(r.Player)} · {int(r.Required)}+ points</div><div class="lab-meta">{int(r.Odds):+d} · {r.Hits10}/10 recent hits · vs {escape(r.Opponent)}</div>')
                st.button('Remove',key='remove_'+item,on_click=change_leg,args=(r,eligible,cap),use_container_width=True)
            text.append(f'{r.Player} {int(r.Required)}+ points')
        text.append('')
    slip='\n'.join(text).strip()
    st.code(slip,language=None)
    st.download_button('Save selections',slip,'NBA_Odds_Lab_legs.txt','text/plain',use_container_width=True)
    st.button('Clear slip',on_click=lambda:st.session_state.update(lab_slip=[]),use_container_width=True)


def render_backtest(logs,defense,margin):
    st.write('Walk-forward test using only games completed before each forecast. Fixed rule: highest standard milestone at least the selected margin below prior scoring average.')
    if st.button('Run historical accuracy test',type='primary',use_container_width=True):
        with st.spinner('Testing chronological predictions…'):
            st.session_state['backtest_result']=(margin,backtest(logs,defense,margin))
    saved=st.session_state.get('backtest_result')
    if saved and saved[0]==margin:
        bt=saved[1]
        if bt.empty: st.warning('Not enough prior games to test.')
        else:
            p=bt.Probability; y=bt.Actual
            a,b,c=st.columns(3)
            a.metric('Forecasts',len(bt)); b.metric('Hit rate',f'{y.mean():.1%}'); c.metric('Brier score',f'{((p-y)**2).mean():.3f}')
            st.metric('Accuracy (50% cutoff)',f'{((p>=.5)==(y==1)).mean():.1%}')
            st.caption(f'Mean predicted probability: {p.mean():.1%}. Lower Brier is better.')
            bt=bt.copy(); bt['Band']=pd.cut(p,[0,.5,.65,.75,.85,.95,1],include_lowest=True)
            cal=bt.groupby('Band',observed=True).agg(Forecasts=('Actual','size'),Predicted=('Probability','mean'),Actual=('Actual','mean')).reset_index()
            cal['Band']=cal.Band.astype(str)
            st.dataframe(cal,hide_index=True,use_container_width=True)
            st.download_button('Export historical forecasts',bt.to_csv(index=False),'NBA_Odds_Lab_backtest.csv','text/csv')
    st.caption('Played-game milestones only. Not historical offered odds, void rules, injury availability, actual tickets or profit. Model not independently validated.')


def main():
    st.set_page_config(page_title='NBA Odds Lab Pro',page_icon='🏀',layout='centered',initial_sidebar_state='collapsed')
    safe_html(CSS)
    safe_html('<div class="lab-header"><div class="lab-kicker">NBA · PLAYER MARKETS</div><div class="lab-brand">NBA Odds Lab Pro</div><div class="lab-sub">V3 · FanDuel odds research · Independent, no wagering</div></div>')
    with st.sidebar:
        st.header('Settings')
        api_key=st.text_input('Odds API key',type='password',value=secret('ODDS_API_KEY')).strip()
        lineup_key=st.text_input('SportsDataIO key (optional)',type='password',value=secret('SPORTSDATAIO_KEY')).strip()
        st.caption('Optional paid lineup feed. Trial/scrambled data is not suitable.')
        count=st.number_input('Target legs',10,50,25,1)
        margin=st.slider('Points below season average',0,15,5)
        min_hits=st.slider('Minimum hits in last 10',0,10,8)
        min_minutes=st.slider('Minimum recent minutes/game',0,40,20)
        cap=st.slider('Max legs per game',1,10,5)
        strict=st.checkbox('Confirmed starters only',value=False)
        unknown=st.checkbox('Allow missing injury reports',value=False)
        st.caption('Flagged injuries are excluded. Not listed does not mean medically cleared.')
    if st.button('Refresh NBA markets',type='primary',use_container_width=True,key='refresh'):
        if not api_key: st.error('Enter your Odds API key in Settings (top-left sidebar).')
        else:
            for k in ('research','backtest_result','lab_slip'): st.session_state.pop(k,None)
            try:
                with st.spinner('Loading current odds and completed games…'):
                    logs,defense,names,teams=history_data(season_year())
                    odds,failures,fetched=odds_data(api_key)
                if odds.empty:
                    st.warning('No current FanDuel milestone lines returned.')
                    for e in failures: st.warning(e)
                else:
                    with st.spinner('Checking injury and lineup feeds…'):
                        warnings=list(failures)
                        try: injuries,covered,injury_at=injury_feed()
                        except Exception as e:
                            injuries,covered,injury_at={},set(),None
                            warnings.append(f'Injury feed unavailable: {type(e).__name__}. All unverified.')
                        dates=tuple(sorted({pd.Timestamp(x).tz_convert(ET).date().isoformat() for x in odds.Start}))
                        lineups={}
                        if lineup_key:
                            lineups,errs=lineup_feed(lineup_key,dates); warnings.extend('Lineup feed '+e for e in errs)
                        else: warnings.append('No lineup key: pregame starters are unconfirmed.')
                        data=rank_candidates(odds,logs,defense,names,teams,injuries,covered,lineups)
                    st.session_state['research']=(data,fetched,injury_at,warnings,logs,defense)
            except Exception as e:
                st.error(f'Research failed: {e if isinstance(e,RuntimeError) else type(e).__name__}. Check app logs and provider availability.')
    if 'research' not in st.session_state:
        st.info('Open Settings at the top left, enter your key, then refresh to load the next 24 hours of NBA markets.')
        return
    data,fetched,injury_at,warnings,logs,defense=st.session_state['research']
    st.caption(f'Odds fetched {pd.Timestamp(fetched).tz_convert(ET).strftime("%b %d %I:%M %p ET")} · Stats through {logs.game_date.max().date()}')
    with st.expander('Data sources & availability',expanded=bool(warnings)):
        st.caption('The Odds API (FanDuel), NBA daily game-log dataset, ESPN injuries, optional SportsDataIO lineups.')
        st.caption(f'Injury feed timestamp: {injury_at or "unavailable"}')
        for w in warnings: st.warning(w)
        st.link_button('Official NBA injury reports','https://www.nba.com/players/injury-report')
    if data.empty:
        st.warning('No players matched a current team and at least 10 completed regular-season appearances.'); return
    now=pd.Timestamp.now(tz='UTC')
    data=data.loc[pd.to_datetime(data.Start,utc=True,errors='coerce').gt(now)].copy()
    if data.empty:
        st.session_state['lab_slip']=[]; st.warning('All loaded games have started. Refresh.'); return
    if now-pd.Timestamp(fetched)>pd.Timedelta(minutes=10): st.warning('Odds snapshot over 10 minutes old. Refresh and verify lines.')
    if (injury_at and now-pd.Timestamp(injury_at)>pd.Timedelta(hours=2)) or not injury_at: st.warning('Injury feed timestamp missing or older than two hours. Verify official reports.')
    if pd.Timestamp(datetime.now(ET).date())-logs.game_date.max()>pd.Timedelta(days=3): st.warning('Historical data may be stale.')
    eligible=eligible_rows(data,margin,min_hits,min_minutes,strict,unknown)
    old=st.session_state.get('lab_slip',[])
    st.session_state['lab_slip']=reconcile_slip(old,eligible,cap)
    if old!=st.session_state['lab_slip']: st.warning('Some selections were removed because they no longer meet your filters or game cap.')
    notice=st.session_state.pop('lab_notice',None)
    if notice: st.warning(notice)
    page=st.radio('Navigation',['Games','Builder','Slip','Research','Accuracy'],horizontal=True,key='lab_nav',label_visibility='collapsed')
    if page!='Slip':
        n=len(st.session_state['lab_slip'])
        st.button(f'Research slip  ·  {n} selections',key='open_slip',type='secondary',use_container_width=True,on_click=navigate,args=('Slip',))
    if page=='Games': render_market(data,eligible,cap)
    elif page=='Builder':
        st.subheader('Parlay builder')
        st.caption(f'{int(count)} legs · {margin}+ points below average · {min_hits}/10 recent hits · {min_minutes}+ minutes · cap {cap}/game')
        selected=select_legs(data,int(count),margin,min_hits,min_minutes,strict,unknown,cap)
        st.metric('Qualifying selections',f'{len(selected)} / {int(count)}')
        if len(selected)<count: st.warning('Not enough qualifying players for a full scenario. No filler picks.')
        if not selected.empty:
            if st.button('Use full selection' if len(selected)==count else 'Review partial selection',type='primary',use_container_width=True):
                st.session_state['lab_slip']=[leg_id(r) for _,r in selected.iterrows()]
                st.success('Selections copied into research slip. Open Slip to review or remove them.')
            for team,part in selected.groupby('Team',sort=True):
                st.markdown(f'**{team}**')
                for _,r in part.iterrows():
                    with st.container(border=True):
                        safe_html(f'<div class="lab-player">{escape(r.Player)} · {int(r.Required)}+ points</div><div class="lab-meta">{int(r.Odds):+d} · {r.Hits10}/10 recent hits · {r.Model:.1%} model</div>')
                        with st.expander('Details'): player_details(r)
    elif page=='Slip': render_slip(eligible,count,cap)
    elif page=='Research':
        search=st.text_input('Search player or team',key='research_search')
        d=data.sort_values(['Model','Market'],ascending=False)
        if search.strip(): d=d.loc[(d.Player+' '+d.Team).str.contains(search.strip(),case=False,regex=False)]
        st.caption(f'{len(d)} milestone lines · 20 per page')
        page_no=st.number_input('Page',1,max(1,math.ceil(len(d)/20)),1,key='research_page')
        for _,r in d.iloc[(page_no-1)*20:page_no*20].iterrows():
            with st.container(border=True):
                safe_html(f'<div class="lab-player">{escape(r.Player)} · {int(r.Required)}+ points</div><div class="lab-meta">{escape(r.Team)} vs {escape(r.Opponent)} · {int(r.Odds):+d}</div>')
                player_details(r)
        st.download_button('Export player research',d.to_csv(index=False),'NBA_Odds_Lab_research.csv','text/csv')
    else: render_backtest(logs,defense,margin)
    st.caption('Independent research only; not affiliated with FanDuel. No wager placement or account access. Verify live availability. Large parlays can lose even when each individual line appears likely.')


if __name__=='__main__':
    main()
