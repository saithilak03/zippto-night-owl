from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Zippto Night Owl', page_icon='🌙', layout='wide')
ROOT = Path(__file__).resolve().parent
ALIASES = {
 'order_id':['order_id','orderid','id_order'], 'status':['order_status','status','delivery_status'],
 'time':['order_timestamp','ordered_at','order_time','created_at','order_datetime','timestamp','placed_at','order_placed_at','order_date'],
 'city':['city','city_name','store_city','customer_city'], 'store_id':['store_id','storeid'], 'customer_id':['customer_id','customerid','user_id'], 'rider_id':['rider_id','riderid'],
 'net_gmv':['net_gmv','net_revenue','gmv_net'], 'gmv':['gmv','gross_merchandise_value','order_value','subtotal','item_total','basket_value','items_total','cart_value','order_amount','total_amount'],
 'discount':['discount','discount_amount','promo_discount','promo_amount','coupon_discount','promo_value','discount_value'], 'refund':['refund','refund_amount','refund_value','refunded_amount'],
 'fee':['delivery_fee','delivery_charge','delivery_fee_amount'], 'cost':['cost','cost_amount','rider_cost','delivery_cost','cost_per_order','amount','cost_inr','cost_per_hour','rider_cost_per_hour'],
 'delivery':['delivered_minutes','delivery_minutes','delivery_time_minutes','delivery_duration_minutes','delivery_duration','delivery_time_mins','delivery_mins','delivery_time_min'],
 'delivered':['delivered_at','delivery_timestamp','delivery_time','actual_delivery_time'], 'promised':['promised_at','promised_delivery_time','eta','promised_time'],
 'group':['experiment_group','variant','group','treatment','assignment','arm'], 'night_enabled':['night_enabled','is_night_enabled','night_eligible','is_night_eligible','night_eligible_flag','night_enabled_flag'],
 'hour':['hour','hour_of_day','local_hour','ist_hour'], 'date':['date','order_date','cost_date','week','week_start'], 'promo':['promo_code','coupon_code','promotion','promo_id'],
 'store':['store_name','store','store_id'], 'rider':['rider_id','rider_type','vehicle_type','rider'], 'customer':['customer_id','customerid','user_id']}

def norm(x): return re.sub(r'[^a-z0-9]+','_',str(x).lower()).strip('_')
def pick(df,key):
    cols={norm(c):c for c in df.columns}
    return next((cols[norm(a)] for a in ALIASES[key] if norm(a) in cols),None)
def num(s):
    if pd.api.types.is_numeric_dtype(s): return pd.to_numeric(s,errors='coerce')
    return pd.to_numeric(s.astype(str).str.replace(r'[^\d.\-]','',regex=True),errors='coerce')
def money(v): return '₹'+format(v,',.2f') if pd.notna(v) else 'N/A'
def fmt(v): return f'{v:,.2f}' if pd.notna(v) else 'N/A'
def pct(v): return f'{v:.2f}%' if pd.notna(v) else 'N/A'
def divide(a,b): return a/b if b else np.nan

def discover(name):
    candidates=[ROOT/name,ROOT/'data'/name,ROOT/'dataset'/name,ROOT/'datasets'/name,ROOT/'input'/name]
    for p in candidates:
        if p.is_file(): return p
    hits=sorted(p for p in ROOT.rglob(name) if not any(x in p.parts for x in ('.git','.venv','venv','__pycache__','node_modules')))
    return hits[0] if hits else None

@st.cache_data(show_spinner=False)
def load(path,mtime):
    return pd.read_csv(path,low_memory=False)

def read(name):
    p=discover(name)
    if p is None: return None
    return load(str(p),p.stat().st_mtime)

def parse_time(s):
    raw=s.astype(str).str.strip()
    # Explicit timezone values are converted to IST; naive values are assumed IST.
    zoned=raw.str.contains(r'(?:Z|[+-]\d{2}:?\d{2})$',case=False,regex=True,na=False)
    out=pd.Series(pd.NaT,index=s.index,dtype='datetime64[ns]')
    if zoned.any():
        out.loc[zoned]=pd.to_datetime(raw.loc[zoned],errors='coerce',utc=True).dt.tz_convert('Asia/Kolkata').dt.tz_localize(None)
    if (~zoned).any():
        vals=pd.to_datetime(raw.loc[~zoned],errors='coerce')
        out.loc[~zoned]=vals
    return out

def join_dim(df,dim,key,attrs):
    if dim is None: return df
    left=pick(df,key); right=pick(dim,key)
    if not left or not right: return df
    cols=[pick(dim,a) for a in attrs if not pick(df,a) and pick(dim,a)]
    if not cols: return df
    d=dim[[right]+list(dict.fromkeys(cols))].copy()
    d[right]=d[right].astype(str)
    if d[right].duplicated().any(): return df
    out=df.copy(); out[left]=out[left].astype(str)
    return out.merge(d,left_on=left,right_on=right,how='left',suffixes=('','_dim'))

def truth(s): return s.astype(str).str.strip().str.lower().isin(['1','true','yes','y','enabled','eligible','night'])

def prepare(raw,stores,customers,riders,exp):
    d=raw.copy(); before=len(d); oid=pick(d,'order_id'); removed=0
    if oid:
        removed=int(d[oid].notna().sum()-d[oid].dropna().nunique()); d=d.drop_duplicates(oid)
    status=pick(d,'status'); status_removed=0
    if status:
        ss=d[status].astype(str).str.strip().str.lower(); mask=ss.isin(['delivered','completed','complete','success','successful'])
        status_removed=int((~mask).sum()); d=d[mask].copy()
    d=join_dim(d,stores,'store_id',['city','night_enabled','store'])
    d=join_dim(d,customers,'customer_id',['city'])
    d=join_dim(d,riders,'rider_id',['rider'])
    d=join_dim(d,exp,'customer_id',['group'])
    if not pick(d,'group'): d=join_dim(d,exp,'order_id',['group'])
    tc=pick(d,'time'); hc=pick(d,'hour')
    d['_time']=parse_time(d[tc]) if tc else pd.NaT
    d['_hour']=d['_time'].dt.hour
    if hc: d['_hour']=d['_hour'].fillna(num(d[hc]))
    dc=pick(d,'date'); d['_date']=d['_time'].dt.normalize()
    if dc: d['_date']=d['_date'].fillna(parse_time(d[dc]).dt.normalize())
    d['_night']=pd.Series(pd.NA,index=d.index,dtype='boolean')
    valid=d['_hour'].between(0,23); d.loc[valid,'_night']=d.loc[valid,'_hour'].between(0,3)
    d['_post']=pd.Series(pd.NA,index=d.index,dtype='boolean'); vd=d['_date'].notna(); d.loc[vd,'_post']=d.loc[vd,'_date']>=pd.Timestamp('2026-09-28')
    nc=pick(d,'net_gmv'); gc=pick(d,'gmv'); disc=pick(d,'discount'); ref=pick(d,'refund'); fee=pick(d,'fee')
    d['_gmv']=num(d[gc]) if gc else np.nan
    d['_discount']=num(d[disc]).fillna(0) if disc else np.nan
    d['_refund']=num(d[ref]).fillna(0) if ref else np.nan
    if nc:
        d['_official_net']=num(d[nc])
        official_basis=f'Provided net GMV: {nc}'
    elif gc and ref:
        d['_official_net']=d['_gmv']-d['_refund']
        official_basis=f'{gc} minus {ref}'
    elif gc:
        d['_official_net']=d['_gmv'].copy()
        official_basis='GMV proxy: refunds unavailable; not verified net GMV'
    else:
        d['_official_net']=np.nan
        official_basis='Unavailable: GMV column not recognized'
    d['_net']=d['_official_net']
    basis=official_basis
    dur=pick(d,'delivery')
    delivered=pick(d,'delivered')
    promised=pick(d,'promised')

    # Actual delivery duration in minutes
    d['_delivery']=num(d['delivered_minutes']) if 'delivered_minutes' in d.columns else np.nan

    # Fallback: calculate duration using timestamps
    if delivered:
        d['_delivery']=d['_delivery'].fillna(
            (parse_time(d[delivered])-d['_time']).dt.total_seconds()/60
        )

    # Remove invalid delivery durations
    d.loc[(d['_delivery']<0)|(d['_delivery']>1440),'_delivery']=np.nan

    # Late delivery calculation
    d['_late']=pd.Series(pd.NA,index=d.index,dtype='boolean')

    if 'promised_minutes' in d.columns:
        target_minutes=num(d['promised_minutes'])
        ok=d['_delivery'].notna() & target_minutes.notna()

        d.loc[ok,'_late']=(
            d.loc[ok,'_delivery']>target_minutes[ok]
        )

    elif promised and delivered:
        actual=parse_time(d[delivered])
        target=parse_time(d[promised])
        ok=actual.notna() & target.notna()

        d.loc[ok,'_late']=actual[ok]>target[ok]
    city=pick(d,'city')
    if city:
        original=d[city].astype('string').str.strip()
        key=original.str.lower().str.replace(r'[^a-z0-9]+','',regex=True)
        mapping={'hyd':'Hyderabad','hyderabad':'Hyderabad','mumbai':'Mumbai','bengaluru':'Bengaluru','bangalore':'Bengaluru','gurugram':'Gurugram','gurgaon':'Gurugram'}
        d['_city']=key.map(mapping).fillna(original.str.title()).replace('',pd.NA).fillna('Unknown')
    else: d['_city']='Unknown'
    return d,{'raw':before,'duplicates':removed,'status_removed':status_removed,'clean':len(d),'basis':basis,'status':status,'id':oid,'time':tc}

def question_text():
    p=discover('questions.md')
    if not p: return []
    text=p.read_text(encoding='utf-8-sig'); out=[]; cur=None
    for line in text.splitlines():
        m=re.match(r'^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Q(?:uestion)?\s*)?(1[0-2]|[1-9])\s*[.):-]\s*(.*?)(?:\*\*)?\s*$',line,re.I)
        if m:
            if cur: out.append(cur)
            cur=(m.group(1)+'. '+m.group(2)).strip()
        elif cur and line.strip() and not line.lstrip().startswith('#'): cur+=' '+line.strip()
    if cur: out.append(cur)
    return out[:12]

st.title('🌙 Zippto Night Owl | Analytics')
st.caption('India AI Open • 28 Sep 2026 launch • Night window: 00:00–04:00 IST')
raw=read('orders.csv')
if raw is None:
    st.error('orders.csv not found. Place the official CSV in data/ or the repository root, then commit and push.')
    st.code('zippto-night-owl/\n├── app.py\n├── requirements.txt\n└── data/\n    ├── orders.csv\n    ├── customers.csv\n    ├── stores.csv\n    ├── riders.csv\n    ├── experiment_assignment.csv\n    ├── cost_sheet.json\n    ├── cost_rider_by_hour.csv\n    └── questions.md')
    st.stop()
aux={n:read(n+'.csv') for n in ['stores','customers','riders','experiment_assignment','cost_rider_by_hour']}
d,meta=prepare(raw,aux['stores'],aux['customers'],aux['riders'],aux['experiment_assignment'])
questions=question_text()
fallback=['Overall order and revenue performance','Night vs day demand and order value','City-level performance','Hourly demand patterns','Launch period comparison','Store and night eligibility performance','Customer repeat behavior','Delivery speed and service levels','Discount and promotion analysis','Refund and revenue leakage','Experiment group comparison','Cost inputs and economic evidence']
labels=[questions[i] if i<len(questions) else f'{i+1}. {fallback[i]}' for i in range(12)]
st.sidebar.title('🌙 Navigation')
page=st.sidebar.radio('Business questions', ['Overview']+[f'Q{i+1}' for i in range(12)]+['Data quality'],format_func=lambda x: x if x in ['Overview','Data quality'] else x+' — '+fallback[int(x[1:])-1])
st.sidebar.divider(); st.sidebar.header('Filters')
cities=sorted(d['_city'].dropna().unique().tolist()); selected=st.sidebar.multiselect('City',cities,default=cities)
x=d[d['_city'].isin(selected)].copy()
if x['_date'].notna().any():
    lo=x['_date'].min().date(); hi=x['_date'].max().date(); dates=st.sidebar.date_input('Date range',(lo,hi),min_value=lo,max_value=hi)
    if len(dates)==2: x=x[x['_date'].between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))]
period=st.sidebar.selectbox('Period',['All hours','Night (00:00–04:00)','Day (04:00–24:00)'])
if period!='All hours': x=x[x['_night']==(period.startswith('Night'))]
st.sidebar.caption(f'{len(x):,} filtered orders • Unknown hours excluded from day/night comparisons.')
if x.empty: st.warning('No orders match the current filters.'); st.stop()
    # PASTE official_answers() HERE
def official_answers():
    launch = pd.Timestamp('2026-09-28')
    post = d[d['_date'] >= launch].copy()

    known = post[post['_night'].notna()].copy()
    night = known[known['_night'] == True]
    day = known[known['_night'] == False]

    def safe_pct(a, b):
        return round(100 * a / b, 2) if b else np.nan

    def avg(frame, col):
        return round(frame[col].mean(), 2)

    def ontime(frame):
        valid = frame['_late'].dropna()
        return safe_pct((valid == False).sum(), len(valid))

    q1 = len(d)

    q2 = 'Pending refund calculation'

    q3 = safe_pct(len(night), len(known))

    q4 = (
        f"Night: ₹{avg(night, '_gmv'):,.2f} | "
        f"Day: ₹{avg(day, '_gmv'):,.2f}"
    )

    q5 = (
        f"Night: {ontime(night)}% | "
        f"Day: {ontime(day)}%"
    )

    q6 = 'Pending cost calculation'

    q7 = 'Pending city contribution margin'

    customer = pick(night, 'customer_id')

    if customer:
        counts = night.groupby(customer).size()
        q8 = safe_pct((counts >= 2).sum(), len(counts))
    else:
        q8 = 'Customer ID unavailable'

    q9 = 'Pending refund calculation'

    q10 = meta['duplicates']

    if 'source_system' in raw.columns:
        q11 = int(
            raw['source_system']
            .astype(str)
            .str.lower()
            .eq('legacy_pos')
            .sum()
        )
    else:
        q11 = 'UTC source unavailable'

    q12 = 'Pending experiment calculation'

    rows = [
        (1, 'Delivered orders after cleaning', q1,
         "SELECT COUNT(*) FROM clean_orders WHERE status='DELIVERED';"),

        (2, 'Net GMV by city since launch', q2,
         "SELECT city, SUM(gmv-refund) AS net_gmv FROM orders WHERE date >= '2026-09-28' GROUP BY city ORDER BY net_gmv DESC;"),

        (3, 'Night order share (%)', f'{q3}%',
         "SELECT 100.0*SUM(is_night)/COUNT(*) FROM orders WHERE date >= '2026-09-28';"),

        (4, 'Night vs day average order value', q4,
         "SELECT period, AVG(gmv) FROM orders WHERE date >= '2026-09-28' GROUP BY period;"),

        (5, 'Night vs day on-time percentage', q5,
         "SELECT period, 100.0*AVG(delivered_minutes <= promised_minutes) FROM orders WHERE date >= '2026-09-28' GROUP BY period;"),

        (6, 'Contribution margin per order', q6,
         "SELECT period, (SUM(net_revenue)-SUM(rider_cost)-SUM(packaging_cost)-SUM(store_cost))/COUNT(*) FROM orders GROUP BY period;"),

        (7, 'Most negative night contribution margin city', q7,
         "SELECT city, SUM(contribution_margin)/COUNT(*) AS cm FROM night_orders GROUP BY city ORDER BY cm ASC LIMIT 1;"),

        (8, 'Night repeat rate (%)', f'{q8}%',
         "SELECT 100.0*COUNT_IF(night_orders>=2)/COUNT(*) FROM customer_night_order_counts;"),

        (9, 'Night vs day refund rate', q9,
         "SELECT period, 100.0*SUM(refunded_gmv)/SUM(gmv) FROM orders GROUP BY period;"),

        (10, 'Duplicate order rows removed', q10,
         "SELECT COUNT(*)-COUNT(DISTINCT order_id) FROM raw_orders;"),

        (11, 'Raw UTC timestamp rows', q11,
         "SELECT COUNT(*) FROM raw_orders WHERE source_system='legacy_pos';"),

        (12, 'Experiment night orders per user and lift', q12,
         "SELECT experiment_group, COUNT(order_id)/COUNT(DISTINCT assigned_user_id) FROM experiment GROUP BY experiment_group;")
    ]

    return pd.DataFrame(
        rows,
        columns=[
            'Q.No',
            'Business Question',
            'Answer',
            'Query Logic'
        ]
    )

def kpis(frame):
    n=len(frame); revenue=frame['_net'].sum(min_count=1); aov=frame['_gmv'].mean(); known=frame['_night'].notna(); share=frame['_night'].mean()*100 if known.any() else np.nan
    for c,(label,val) in zip(st.columns(4),[('Orders',f'{n:,}'),('GMV (refunds unavailable)',money(revenue)),('Average order value',money(aov)),('Night order share',pct(share))]): c.metric(label,val)

def chart(series,kind='bar',title=None):
    if title: st.subheader(title)
    if series.empty or series.dropna().empty: st.info('Not available with current data/filters.'); return
    data=series.rename('Value').to_frame() if isinstance(series,pd.Series) else series
    if kind=='line': st.line_chart(data)
    else: st.bar_chart(data)

def table(data): st.dataframe(data,use_container_width=True)
def group(col):
    c=pick(x,col)
    if not c: st.info(f'No recognized {col} field.'); return None
    return x[c].fillna('Unknown').astype(str)

def byperiod():
    y=x[x['_night'].notna()].copy(); y['Period']=np.where(y['_night'],'Night','Day')
    return y.groupby('Period').agg(Orders=('_net','size'),Revenue=('_official_net',lambda s:s.sum(min_count=1)),AOV=('_gmv','mean'),Delivery_min=('_delivery','mean'),Late_pct=('_late','mean'))

def qview(i):
    st.header(labels[i])
    if i==0:
        st.caption('Q1: delivered orders after deduplication and status filtering; all available dates, ignoring sidebar filters.')
        st.metric('Delivered orders after cleaning (all available weeks)',f"{meta['clean']:,}")
        st.caption(f"Source rows: {meta['raw']:,}; duplicate IDs removed: {meta['duplicates']:,}; non-delivered rows removed: {meta['status_removed']:,}. Status column: {meta['status']}.")
        if not meta['status'] or not meta['id']: st.warning('Cleaning is incomplete: status or order ID column not recognized.')
        return
    if i in (1,2):
        y=d[d['_post'].eq(True)].copy()
        st.caption('Since launch: 28 September 2026 onward. Sidebar filters are not applied to these official answers.')
        if y.empty: st.warning('No orders with recognized dates on or after launch.'); return
        if i==1:
            if not y['_official_net'].notna().any(): st.warning('Official net GMV unavailable: gross GMV or refunds not recognized.'); return
            a=y.groupby('_city')['_official_net'].sum(min_count=1).dropna().sort_values(ascending=False).to_frame('Net GMV')
            a.insert(0,'Rank',range(1,len(a)+1))
            table(a); chart(a['Net GMV'],title='City net GMV ranking'); st.caption('Official formula: GMV minus refunds; no discount or delivery fee adjustment.'); return
        known=y['_night'].notna()
        if not known.any(): st.warning('No valid order hours available.'); return
        n=int(y.loc[known,'_night'].sum()); denom=int(known.sum())
        st.metric('Night order share since launch',pct(n/denom*100))
        st.write(f'Night orders: {n:,} / orders with known hour: {denom:,}; unknown hours excluded: {len(y)-denom:,}.')
        return
    st.warning('Exploratory analysis only: the exact official question-to-calculation mapping has not been verified for this section.')
    kpis(x)
    if not questions: st.caption('Provisional question: official questions.md not found or not parsed.')
    if i==0:
        chart(x.groupby('_date').size(),'line','Orders over time'); chart(x.groupby('_date')['_net'].sum(min_count=1),'line','Revenue over time'); table(x.groupby('_city').agg(Orders=('_net','size'),Revenue=('_official_net',lambda s:s.sum(min_count=1)),AOV=('_gmv','mean')))
    elif i==1:
        a=byperiod(); a['Late_pct']*=100; table(a); chart(a[['Orders','AOV']]); st.caption('Night share denominator: orders with known hour.')
    elif i==2:
        a=x.groupby('_city').agg(Orders=('_net','size'),Revenue=('_official_net',lambda s:s.sum(min_count=1)),AOV=('_gmv','mean'),Night_share=('_night','mean')); a['Night_share']*=100; table(a); chart(a['Revenue'])
    elif i==3:
        a=x.groupby('_hour').agg(Orders=('_net','size'),AOV=('_gmv','mean')); table(a); chart(a['Orders'],title='Orders by local hour')
    elif i==4:
        y=x[x['_post'].notna()].copy(); y['Launch period']=np.where(y['_post'],'On/after 28 Sep','Before 28 Sep'); a=y.groupby('Launch period').agg(Orders=('_net','size'),Revenue=('_official_net',lambda s:s.sum(min_count=1)),AOV=('_gmv','mean')); table(a); chart(a['Orders']); st.caption('Descriptive comparison only; unequal observation windows are not normalized.')
    elif i==5:
        g=group('store'); en=pick(x,'night_enabled')
        if g is not None:
            a=x.groupby(g).agg(Orders=('_net','size'),Revenue=('_official_net',lambda s:s.sum(min_count=1)),Night_share=('_night','mean')); a['Night_share']*=100; table(a.sort_values('Orders',ascending=False)); chart(a['Orders'].nlargest(15),title='Top 15 stores')
        if en: table(x.assign(Eligible=truth(x[en])).groupby('Eligible').agg(Orders=('_net','size'),Night_share=('_night','mean')))
    elif i==6:
        g=group('customer')
        if g is not None:
            counts=x.groupby(g).size(); a=pd.Series({'Unique customers':len(counts),'Repeat customers':int((counts>1).sum()),'Repeat customer share':counts.gt(1).mean()*100,'Orders per customer':counts.mean()}); table(a); chart(counts.value_counts().sort_index().head(20),title='Orders per customer distribution (first 20 counts)'); st.caption('Repeat behavior is within selected filters and may be incomplete.')
    elif i==7:
        a=byperiod(); a['Late_pct']*=100; table(a[['Delivery_min','Late_pct']]); chart(x.groupby('_hour')['_delivery'].mean(),'line','Average delivery minutes by hour'); st.caption('Late rate uses only orders with both actual and promised timestamps.')
    elif i==8:
        pc=pick(x,'promo'); has=x['_discount'].notna(); y=x[has].copy()
        if pc: y['Promo']=np.where(y[pc].notna()&y[pc].astype(str).str.strip().ne(''),'With promo','No promo')
        elif has.any(): y['Promo']=np.where(y['_discount']>0,'Discounted','No discount')
        else: st.info('No recognized promotion or discount field.'); return
        a=y.groupby('Promo').agg(Orders=('_net','size'),Discount=('_discount','sum'),AOV=('_gmv','mean')); table(a); chart(a['Discount'])
    elif i==9:
        if x['_refund'].notna().any():
            a=x.groupby('_city').agg(Refund=('_refund','sum'),Revenue=('_official_net',lambda s:s.sum(min_count=1))); a['Refund_pct_of_revenue']=np.where(a['Revenue']>0,100*a['Refund']/a['Revenue'],np.nan); table(a); chart(a['Refund']); st.caption('Refund / net revenue is a descriptive ratio, not gross-sales leakage.')
        else: st.info('No recognized refund column.')
    elif i==10:
        g=group('group')
        if g is not None:
            y=x[g.ne('Unknown')].copy(); gg=g[g.ne('Unknown')]; a=y.groupby(gg).agg(Orders=('_net','size'),Revenue=('_official_net',lambda s:s.sum(min_count=1)),AOV=('_gmv','mean'),Night_share=('_night','mean')); a['Night_share']*=100; table(a); chart(a['AOV']); st.caption('Descriptive order-level comparison only. Do not interpret as a causal experiment result without assignment unit, exposure and proper denominators.')
    elif i==11:
        st.info('Cost tables are displayed as supplied. Profit or unit economics require verified cost units and joins; they are not inferred here.')
        for name in ['cost_sheet.json','cost_rider_by_hour.csv']:
            p=discover(name); st.subheader(name)
            if not p: st.warning('Not found'); continue
            if name.endswith('.json'):
                try: st.json(json.loads(p.read_text(encoding='utf-8-sig')))
                except (ValueError,OSError) as e: st.error(str(e))
            else:
                c=aux['cost_rider_by_hour']; table(c.head(200)); st.caption(f'{len(c):,} cost rows; showing first 200.')

if page=='Overview':
    st.subheader('Official Business Questions — Answer Table')
    st.caption('Official calculations use all cities and the complete applicable analysis period, independent of sidebar filters.')

    answers = official_answers()

    st.dataframe(
        answers,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        'Download Answer Table CSV',
        answers.to_csv(index=False).encode('utf-8'),
        'zippto_official_answers.csv',
        'text/csv'
    )
    kpis(x); st.caption(meta['basis']); a,b=st.columns(2)
    with a: chart(x.groupby('_date').size(),'line','Daily orders')
    with b: chart(x.groupby('_city').size(),title='Orders by city')
    a,b=st.columns(2)
    with a: chart(x.groupby('_hour').size(),title='Hourly orders')
    with b: chart(byperiod()['AOV'],title='Average gross order value by period')
    st.subheader('12 business questions')
    for i,q in enumerate(labels):
        if st.button(q,key=f'q{i}',use_container_width=True): st.session_state['selected_q']=i+1
    if 'selected_q' in st.session_state: qview(st.session_state['selected_q']-1)
    st.caption('Use the sidebar to navigate directly. Official wording is loaded when available; only Q1–Q3 have been matched to the supplied question wording. Q4–Q12 are exploratory until verified.')
elif page=='Data quality':
    st.header('Data quality and assumptions'); table(pd.Series(meta)); st.write('Timestamp coverage:',pct(x['_time'].notna().mean()*100)); st.write('Known night/day:',pct(x['_night'].notna().mean()*100)); st.write('Revenue coverage:',pct(x['_net'].notna().mean()*100)); st.write('Delivery duration coverage:',pct(x['_delivery'].notna().mean()*100)); st.write('Late-status coverage:',pct(x['_late'].notna().mean()*100)); st.caption('Timezone: explicit offsets converted to IST; naive timestamps assumed IST. Duplicate order IDs keep first row. Status filter only applied when a recognized status field exists. Dimension joins require unique keys. No benchmark values are hard-coded.');
    with st.expander('Order columns'): table(pd.DataFrame({'Column':raw.columns.astype(str),'Non-null %':raw.notna().mean().values*100}))
else: qview(int(page[1:])-1)
