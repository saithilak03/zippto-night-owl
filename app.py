"""Zippto Night Owl analytics. Run: python -m streamlit run app.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LAUNCH = pd.Timestamp('2026-09-28')
CITY_MAP = {'bengaluru':'Bengaluru','bangalore':'Bengaluru','blr':'Bengaluru',
            'mumbai':'Mumbai','bombay':'Mumbai','gurugram':'Gurugram','gurgaon':'Gurugram',
            'hyderabad':'Hyderabad','hyd':'Hyderabad'}


def read_inputs(root=ROOT):
    root = Path(root)
    folder = root / 'data' if (root / 'data' / 'orders.csv').exists() else root
    def csv(name): return pd.read_csv(folder / name, low_memory=False)
    return (csv('orders.csv'), csv('stores.csv'), csv('experiment_assignment.csv'),
            json.loads((folder / 'cost_sheet.json').read_text(encoding='utf-8')),
            csv('cost_rider_by_hour.csv'))


def build_analysis(raw, stores, assignment, costs, rider):
    required = {'order_id','created_at','source_system','status','gmv','discount','delivery_fee',
                'city','customer_id','store_id','promised_minutes','delivered_minutes','is_test'}
    if not required.issubset(raw.columns):
        raise ValueError(f'Missing order columns: {sorted(required-set(raw.columns))}')
    if raw.order_id.isna().any(): raise ValueError('Missing order IDs')
    if not raw.source_system.isin(['app','legacy_pos']).all(): raise ValueError('Unknown timestamp source')
    d = raw.copy()
    # App timestamps are already IST wall-clock; legacy_pos timestamps are UTC.
    # Parse both as naive wall-clock values, then shift ONLY legacy_pos by 330 minutes.
    wall = pd.to_datetime(d.created_at.astype(str).str.strip().str.replace(r'Z$','',regex=True), errors='raise', format='mixed')
    d['ts_ist'] = wall + pd.to_timedelta(d.source_system.eq('legacy_pos').astype(int)*330, unit='m')
    d['city'] = d.city.astype('string').str.strip().str.lower().map(CITY_MAP)
    if d.city.isna().any(): raise ValueError('Unknown city spelling; extend CITY_MAP after checking source')
    before = len(d)
    d = d.drop_duplicates('order_id', keep='first').copy()
    test = d.is_test.astype('string').str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False})
    if test.isna().any(): raise ValueError('Unrecognized is_test values')
    clean = d.loc[~test & d.status.eq('DELIVERED')].copy()
    refunds = d.loc[~test & d.status.eq('REFUNDED')].copy()
    refunds['base'] = refunds.order_id.astype(str).str.removesuffix('-R')
    if not refunds.order_id.astype(str).str.endswith('-R').all(): raise ValueError('Unexpected refund ID format')
    if not refunds.base.isin(clean.order_id).all(): raise ValueError('Refunds without delivered original orders')
    if (refunds.gmv > 0).any(): raise ValueError('Expected negative refund GMV')
    clean['refund'] = clean.order_id.map(refunds.groupby('base').gmv.sum()).fillna(0.0)
    clean['net_gmv'] = clean.gmv + clean.refund
    clean['hour'] = clean.ts_ist.dt.hour
    clean['date'] = clean.ts_ist.dt.normalize()
    clean['period'] = np.where(clean.hour.lt(4),'Night','Day')
    clean['on_time'] = clean.delivered_minutes.le(clean.promised_minutes).where(clean.delivered_minutes.notna() & clean.promised_minutes.notna())
    post = clean.loc[clean.ts_ist.ge(LAUNCH)].copy()
    if post.empty: raise ValueError('No orders since launch')
    rider_map = rider.set_index('hour').rider_cost_per_order
    if not set(range(24)).issubset(rider_map.index): raise ValueError('Missing rider costs')
    post['net_revenue'] = (post.net_gmv-post.discount)*costs['gross_margin_on_goods']+post.delivery_fee
    post['rider_cost'] = post.hour.map(rider_map)
    post['packaging'] = costs['packaging_cost_per_order']
    post['variable_cm'] = post.net_revenue-post.rider_cost-post.packaging
    dates = pd.date_range(LAUNCH,post.date.max(),freq='D')
    enabled = stores.loc[stores.night_enabled.astype('string').str.lower().isin(['true','1','yes'])].copy()
    if enabled.store_id.duplicated().any(): raise ValueError('Duplicate store IDs')
    enabled['city'] = enabled.city.astype('string').str.strip().str.lower().map(CITY_MAP)
    if enabled.city.isna().any(): raise ValueError('Unknown store city')
    calendar = enabled[['store_id','city']].merge(pd.DataFrame({'date':dates}),how='cross')
    counts = post.loc[post.period.eq('Night')].groupby(['store_id','date']).size()
    calendar['orders'] = calendar.set_index(['store_id','date']).index.map(counts).fillna(0).astype(int)
    calendar['fixed_cost'] = costs['night_store_cost_per_store_per_night_inr']
    fixed_city = calendar.groupby('city').fixed_cost.sum()
    summary = post.groupby('period').agg(orders=('order_id','size'),gmv=('gmv','sum'),refund=('refund','sum'),ontime=('on_time','mean'),variable_cm=('variable_cm','sum'),aov=('gmv','mean'))
    summary['fixed_cost'] = 0.0
    summary.loc['Night','fixed_cost'] = calendar.fixed_cost.sum()
    summary['cm_per_order'] = (summary.variable_cm-summary.fixed_cost)/summary.orders
    summary['refund_rate'] = -100*summary.refund/summary.gmv
    city = post.groupby('city').net_gmv.sum().sort_values(ascending=False).rename('net_gmv')
    nc = post.loc[post.period.eq('Night')].groupby('city').agg(night_orders=('order_id','size'),variable_cm=('variable_cm','sum'))
    nc['fixed_cost'] = fixed_city
    nc['cm_per_order'] = (nc.variable_cm-nc.fixed_cost)/nc.night_orders
    repeat = post.loc[post.period.eq('Night')].groupby('customer_id').size()
    if assignment.customer_id.duplicated().any(): raise ValueError('Duplicate experiment assignments')
    night_counts = post.loc[post.period.eq('Night')].groupby('customer_id').size()
    exp = assignment.merge(night_counts.rename('night_orders'),left_on='customer_id',right_index=True,how='left')
    exp['night_orders'] = exp.night_orders.fillna(0)
    exp_summary = exp.groupby('experiment_group').agg(users=('customer_id','size'),night_orders=('night_orders','sum'))
    exp_summary['orders_per_user'] = exp_summary.night_orders/exp_summary.users
    lift = (exp_summary.loc['free_delivery','orders_per_user']/exp_summary.loc['control','orders_per_user']-1)*100
    audit = {'raw':before,'duplicates':before-len(d),'deduplicated':len(d),'test_removed':int(test.sum()),'clean':len(clean),'refund_rows':len(refunds),'utc_rows':int(raw.source_system.eq('legacy_pos').sum()),'post_orders':len(post),'calendar_nights':len(dates),'enabled_stores':len(enabled),'zero_order_store_nights':int(calendar.orders.eq(0).sum()),'night_customers':len(repeat),'repeat_customers':int(repeat.ge(2).sum()),'last_ist':str(post.ts_ist.max())}
    assert len(clean)+int(test.sum())+int((~test & ~d.status.eq('DELIVERED')).sum()) == len(d)
    assert calendar.orders.sum() == post.period.eq('Night').sum()
    return {'clean':clean,'post':post,'summary':summary,'city':city,'night_city':nc,'repeat':repeat,'experiment':exp_summary,'lift':lift,'calendar':calendar,'audit':audit}


def official_answers(a):
    s=a['summary']; n=s.loc['Night']; d=s.loc['Day']; audit=a['audit']; exp=a['experiment']
    rows=[
    (1,'Delivered orders after cleaning (all 16 weeks)',f"{audit['clean']:,}","SELECT COUNT(*) FROM clean_orders;"),
    (2,'Net GMV by city since launch',' | '.join(f'{c}: ₹{v:,.2f}' for c,v in a['city'].items()),"SELECT city, SUM(net_gmv) FROM post_orders GROUP BY city ORDER BY SUM(net_gmv) DESC;"),
    (3,'Night order share (%)',f"{100*n.orders/(n.orders+d.orders):.2f}%","SELECT 100.0*SUM(CASE WHEN period='Night' THEN 1 ELSE 0 END)/COUNT(*) FROM post_orders;"),
    (4,'Night vs day average order value',f'Night: ₹{n.aov:,.2f} | Day: ₹{d.aov:,.2f}',"SELECT period, AVG(gmv) FROM post_orders GROUP BY period;"),
    (5,'Night vs day on-time percentage',f'Night: {100*n.ontime:.2f}% | Day: {100*d.ontime:.2f}%',"SELECT period, 100.0*AVG(CASE WHEN delivered_minutes IS NULL OR promised_minutes IS NULL THEN NULL WHEN delivered_minutes<=promised_minutes THEN 1.0 ELSE 0.0 END) FROM post_orders GROUP BY period;"),
    (6,'Contribution margin per order',f'Night: ₹{n.cm_per_order:,.2f} | Day: ₹{d.cm_per_order:,.2f}',"SELECT p.period, (SUM(p.variable_cm)-MAX(COALESCE(f.fixed_cost,0)))/COUNT(*) FROM post_orders p LEFT JOIN period_fixed_cost f ON p.period=f.period GROUP BY p.period;"),
    (7,'Lowest night contribution margin city',f"{a['night_city'].cm_per_order.idxmin()} (₹{a['night_city'].cm_per_order.min():,.2f}/order)","SELECT city, (SUM(variable_cm)-MAX(fixed_cost))/COUNT(*) AS cm_per_order FROM night_orders_with_city_fixed_cost GROUP BY city ORDER BY cm_per_order ASC LIMIT 1;"),
    (8,'Night repeat rate (%)',f"{100*a['repeat'].ge(2).mean():.2f}%","SELECT 100.0*AVG(CASE WHEN night_orders>=2 THEN 1.0 ELSE 0.0 END) FROM (SELECT customer_id, COUNT(*) AS night_orders FROM post_orders WHERE period='Night' GROUP BY customer_id) c;"),
    (9,'Night vs day refund rate',f'Night: {n.refund_rate:.2f}% | Day: {d.refund_rate:.2f}%',"SELECT period, -100.0*SUM(refund)/SUM(gmv) FROM post_orders GROUP BY period;"),
    (10,'Duplicate raw order rows removed',f"{audit['duplicates']:,}","SELECT COUNT(*)-COUNT(DISTINCT order_id) FROM raw_orders;"),
    (11,'Raw UTC timestamp rows',f"{audit['utc_rows']:,}","SELECT COUNT(*) FROM raw_orders WHERE source_system='legacy_pos';"),
    (12,'Experiment night orders per assigned user and lift',f"Free: {exp.loc['free_delivery','orders_per_user']:.4f} | Control: {exp.loc['control','orders_per_user']:.4f} | Lift: {a['lift']:.2f}%","SELECT experiment_group, SUM(night_orders)*1.0/COUNT(*) FROM assigned_users_with_night_counts GROUP BY experiment_group; -- lift = 100*(free/control-1)")]
    return pd.DataFrame(rows,columns=['Q.No','Business Question','Answer','Query Logic'])


def money(v): return (f'-₹{abs(v):,.2f}' if v < 0 else f'₹{v:,.2f}') if pd.notna(v) else 'N/A'
def main():
    import streamlit as st
    st.set_page_config(page_title='Zippto Night Owl',page_icon='🌙',layout='wide')
    @st.cache_data(show_spinner='Loading and validating source data...')
    def load(root): return build_analysis(*read_inputs(root))
    try: a=load(ROOT)
    except (FileNotFoundError,ValueError,KeyError) as e:
        st.error(f'Cannot build analytics: {e}'); st.stop()
    st.title('🌙 Zippto Night Owl | Analytics')
    st.caption('India AI Open • Launch: 28 Sep 2026 IST • Night: 00:00–04:00 IST')
    names=['Delivered orders after cleaning','Net GMV by city','Night order share','Average order value','On-time delivery','Contribution margin','Lowest night CM city','Night repeat rate','Refund rate','Duplicate rows removed','Raw UTC rows','Experiment lift']
    st.sidebar.title('🌙 Navigation')
    page=st.sidebar.radio('Business questions',['Overview']+[f'Q{i}' for i in range(1,13)]+['Data quality'],format_func=lambda p: p if not p.startswith('Q') else p+' — '+names[int(p[1:])-1])
    st.sidebar.divider(); st.sidebar.header('Exploration filters')
    clean=a['clean']; cities=sorted(clean.city.unique()); selected=st.sidebar.multiselect('City',cities,default=cities)
    dates=st.sidebar.date_input('Order date range',(clean.date.min().date(),clean.date.max().date()),min_value=clean.date.min().date(),max_value=clean.date.max().date())
    period=st.sidebar.selectbox('Period',['All hours','Night','Day'])
    x=clean.loc[clean.city.isin(selected)].copy()
    if isinstance(dates,(list,tuple)) and len(dates)==2: x=x.loc[x.date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))]
    if period!='All hours': x=x.loc[x.period.eq(period)]
    st.sidebar.caption(f'{len(x):,} filtered delivered orders. Official answers always use all cities and required dates.')
    answers=official_answers(a)
    if page=='Overview':
        st.subheader('Official Business Questions — Answer Table')
        st.caption('Official calculations use the full applicable analysis period, independent of sidebar filters. Query Logic uses named intermediate tables; see definitions below.')
        st.dataframe(answers,hide_index=True,use_container_width=True,height=500)
        st.download_button('Download official answers (CSV)',answers.to_csv(index=False).encode('utf-8'),'zippto_official_answers.csv','text/csv')
        st.subheader('Filtered exploration')
        if x.empty: st.info('No orders match the current filters.')
        else:
            cols=st.columns(4)
            cols[0].metric('Delivered orders',f'{len(x):,}')
            cols[1].metric('Net GMV',money(x.net_gmv.sum()))
            cols[2].metric('Gross AOV',money(x.gmv.mean()))
            cols[3].metric('Night share',f'{100*x.period.eq("Night").mean():.2f}%')
            st.bar_chart(x.groupby('city').net_gmv.sum().sort_values(ascending=False))
            st.line_chart(x.groupby('date').size())
    elif page=='Data quality':
        st.subheader('Cleaning and reconciliation')
        st.dataframe(pd.Series(a['audit'],name='Value'),use_container_width=True)
        st.write('Night/day counts in cleaned data',clean.period.value_counts())
    else:
        i=int(page[1:])-1; st.header(f'Q{i+1} — {names[i]}')
        st.metric('Official answer',answers.iloc[i]['Answer'])
        st.code(answers.iloc[i]['Query Logic'],language='sql')
        if i==1: st.dataframe(a['city'].to_frame(),use_container_width=True)
        elif i in [2,3,4,5,8]: st.dataframe(a['summary'],use_container_width=True)
        elif i==6: st.dataframe(a['night_city'].sort_values('cm_per_order'),use_container_width=True)
        elif i==7: st.write(f"{a['audit']['repeat_customers']:,} repeat customers out of {a['audit']['night_customers']:,} night customers.")
        elif i==11: st.dataframe(a['experiment'],use_container_width=True)
        elif i in [0,9,10]: st.dataframe(pd.Series(a['audit'],name='Value'),use_container_width=True)
        st.caption('Official answers are not changed by the exploration filters.')
    with st.expander('Methodology and assumptions'):
        st.markdown('''
- App timestamps are IST wall-clock; legacy_pos timestamps are UTC and shifted +05:30.
- Deduplicate by order_id, keeping first; remove tests; keep delivered orders. Refund rows are separately linked by removing -R.
- Net GMV = original GMV + linked negative refunds. Refund rate = negative linked refund / gross GMV.
- Goods revenue = 22% × (net GMV − original discount) + original delivery fee. Refunds reduce goods revenue; original discounts and delivery fees are retained.
- Contribution margin = goods revenue − hourly rider cost − packaging − fixed night store cost. All enabled store-nights from launch through the last observed date are charged, including zero-order nights. The last observed date is treated as a store-night even if incomplete.
- Experiment denominators include all assigned users, including zero-order users. Lift is descriptive, not a significance test.
- Query Logic is SQL-style pseudocode over the named prepared tables; the executed implementation is pandas, not a SQL database.
''')

if __name__=='__main__': main()
