from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import os
import pandas as pd
import streamlit as st
from engine import api_get, extract, clean_logs, analyze

st.set_page_config(page_title='NBA Odds Lab',page_icon='🏀',layout='wide')
st.title('NBA Odds Lab')
st.caption('FanDuel market research • season scoring • historical consistency')
st.info('Read-only research. Historical hit rates are not forecasts. Injuries, minutes restrictions and same-game dependencies can change results. No bet placement or account connection.')
try: secret=st.secrets.get('ODDS_API_KEY','')
except Exception: secret=''
key=st.sidebar.text_input('The Odds API key',value=os.getenv('ODDS_API_KEY',secret),type='password',help='Stored in this session; never included in exports.')
st.sidebar.link_button('Get an API key','https://the-odds-api.com/')
local=ZoneInfo('America/New_York'); today=datetime.now(local).date()
day=st.sidebar.date_input('Game date (Eastern)',today,min_value=today)
season_start=day.year if day.month>=10 else day.year-1
season=st.sidebar.text_input('NBA season',f'{season_start}-{(season_start+1)%100:02d}')
gap=st.sidebar.number_input('Minimum points below season average',min_value=0.0,max_value=25.0,value=5.0,step=0.5)
min_games=st.sidebar.slider('Minimum completed games',5,30,10)
max_age=st.sidebar.slider('Maximum quote age (minutes)',5,120,30)
closest=st.sidebar.checkbox('Prefer closest eligible line to average minus gap',False)
max_rows=st.sidebar.slider('Number of players to display',5,40,25)
exclude=st.sidebar.text_area('Exclude players (one full name per line)',help='Manually enter unavailable, questionable or minutes-restricted players.')
st.sidebar.link_button('Official NBA injury reports','https://official.nba.com/nba-injury-report/')
source=st.radio('Scoring history source',['NBA.com via nba_api','Upload game-log CSV'],horizontal=True)
upload=st.file_uploader('Game logs CSV (PLAYER_NAME, GAME_DATE, PTS; optional GAME_ID, PLAYER_ID, MIN)',type='csv') if source.startswith('Upload') else None
@st.cache_data(ttl=1800,show_spinner=False)
def get_logs(season):
    from nba_api.stats.endpoints import playergamelogs
    return playergamelogs.PlayerGameLogs(season_nullable=season,season_type_nullable='Regular Season',timeout=40).get_data_frames()[0]
if st.button('Fetch FanDuel markets and analyze',type='primary'):
    st.session_state.pop('snapshot',None)
    if not key.strip(): st.error('Enter an Odds API key first.'); st.stop()
    try:
        with st.spinner('Loading scoring history…'):
            raw=pd.read_csv(upload) if upload is not None else get_logs(season) if source.startswith('NBA') else None
            if raw is None: st.error('Upload a game-log CSV.');st.stop()
            logs=clean_logs(raw,day)
            if logs.empty: st.error('No completed game logs available for that date.');st.stop()
    except Exception:
        st.error('Could not load NBA game logs. NBA.com may block hosted servers; use the CSV option with the required columns.');st.stop()
    try: events,quota=api_get('/events',key.strip())
    except RuntimeError as e: st.error(str(e));st.stop()
    now=datetime.now(timezone.utc)
    eligible=[e for e in events if (t:=datetime.fromisoformat(e['commence_time'].replace('Z','+00:00'))).astimezone(local).date()==day and t>now]
    if not eligible: st.warning('No upcoming games were returned for the selected date.');st.stop()
    rows=[]; errors=[]; missing=[]
    prog=st.progress(0,text='Requesting FanDuel markets by game')
    for i,e in enumerate(eligible):
        try:
            data,quota=api_get(f"/events/{e['id']}/odds",key.strip(),bookmakers='fanduel',markets='player_points,player_points_alternate',oddsFormat='american')
            found=extract(data);rows.extend(found)
            if not found:missing.append(e['away_team']+' @ '+e['home_team'])
        except RuntimeError as err:errors.append(e['away_team']+' @ '+e['home_team']+': '+str(err))
        prog.progress((i+1)/len(eligible))
    prog.empty()
    st.session_state['snapshot']=(rows,logs,quota,errors,missing,len(eligible),datetime.now(timezone.utc),day,season)
if 'snapshot' not in st.session_state: st.stop()
rows,logs,quota,errors,missing,n,stamp,snapday,snapseason=st.session_state['snapshot']
if (snapday,snapseason)!=(day,season):st.warning('Date or season changed. Fetch again.');st.stop()
result,unmatched,stale=analyze(rows,logs,gap,min_games,exclude.splitlines(),closest,max_age)
st.caption(f'Fetched {stamp:%Y-%m-%d %H:%M UTC} • {n} upcoming games • API credits remaining: {quota}')
if errors:st.warning('Partial coverage: '+'; '.join(errors))
if missing:st.warning('No usable FanDuel points markets: '+'; '.join(missing))
if unmatched:st.caption('Unmatched or insufficient logs: '+', '.join(unmatched))
if stale:st.caption(f'{stale} eligible quotes excluded for missing/stale timestamps.')
if result.empty:st.warning('No qualifying current lines. Refresh or review filters. No lines are fabricated.');st.stop()
a,b,c=st.columns(3);a.metric('Qualifying players',len(result));b.metric('Displayed',min(len(result),max_rows));c.metric('Minimum scoring gap',f'{gap:g} pts')
show=result.head(max_rows).copy()
show['Season history']=show.apply(lambda x:f"{x.hits}/{x.games}",axis=1)
show['Last 10 history']=show.apply(lambda x:f"{x.recent_hits}/{x.recent_games}",axis=1)
show['Odds']=show.odds.map(lambda x:f'{x:+g}')
cols=['player','matchup','target','ppg','gap','Odds','Season history','Last 10 history','lower_bound','implied','last_game','updated']
st.dataframe(show[cols],hide_index=True,use_container_width=True,column_config={'player':'Player','target':'Points needed (X+)','ppg':'Season PPG','gap':'Below PPG','lower_bound':st.column_config.NumberColumn('Historical Wilson lower bound',format='percent'),'implied':st.column_config.NumberColumn('Raw odds implied %',format='percent')})
if len(result)<max_rows:st.warning('Fewer players qualify than requested. No filler picks added.')
st.caption('Ranked by a conservative historical hit-rate statistic, then recent hit rate and raw implied odds. The Wilson bound describes uncertainty in past samples, not tomorrow’s probability. The book’s raw implied probability includes margin. No automated injury clearance, no confirmed parlay pricing or joint-probability estimate.')
st.download_button('Download research CSV',show.drop(columns=['key']).to_csv(index=False),'nba_odds_research.csv','text/csv')
