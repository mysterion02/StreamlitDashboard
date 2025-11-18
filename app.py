# streamlit_dashboard_app.py
# Streamlit survey dashboard for 2-row header CSVs (row0=category, row1=question)
# - No "Misc" fallback
# - Overall computed from base filters (region-agnostic)
# - Single Region filter controls comparisons
# - Function/Level/Tenure are filters only
# - Two open-text feedback columns displayed in scrollable boxes (excluded from numeric aggregation)
# - Distribution/histogram view removed per request
#
# Run:
#   pip install streamlit pandas numpy plotly
#   streamlit run streamlit_dashboard_app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import re
from html import escape

st.set_page_config(page_title='redPulse Survey Dashboard', layout='wide')
st.title('redPulse — Survey dashboard (Region comparison)')

# ---------- helpers ----------
@st.cache_data
def load_csv_2row_header(buffer):
    try:
        return pd.read_csv(buffer, header=[0,1], encoding='utf-8', low_memory=False)
    except Exception:
        buffer.seek(0)
        return pd.read_csv(buffer, header=[0,1], encoding='latin1', low_memory=False)

def normalize_text(s: str) -> str:
    if s is None:
        return ''
    s = str(s)
    s = s.lstrip('\ufeff').strip()
    s = s.replace('：', ':').replace('꞉', ':').replace('﹕', ':')
    s = re.sub(r'\s+', ' ', s)
    return s

def display_label_from_second(col_tuple):
    second = normalize_text(col_tuple[1])
    if ':' in second:
        return second.split(':', 1)[1].strip()
    return second

def section_name_from_tuple(norm_tuple):
    top = normalize_text(norm_tuple[0])
    second = normalize_text(norm_tuple[1])
    if top and not top.lower().startswith('unnamed'):
        return top
    if ':' in second:
        return second.split(':', 1)[0].strip()
    return second or 'Unknown'

def render_scrollable_text_list(responses, height_px=300):
    safe_items = [escape(str(x)) for x in responses if pd.notna(x) and str(x).strip() != '']
    if not safe_items:
        return "<i>No responses</i>"
    html = '<div style="overflow:auto; max-height:%dpx; padding:8px; border:1px solid rgba(128,128,128,0.25); border-radius:4px;">' % height_px
    for i, it in enumerate(safe_items, start=1):
        html += f'<div style="margin-bottom:8px;"><b>{i}.</b> {it}</div>'
    html += '</div>'
    return html

def compute_section_means_df(df_local: pd.DataFrame, sec_map: dict) -> pd.DataFrame:
    rows = []
    for sec, cols in sec_map.items():
        if not cols:
            rows.append(pd.Series([np.nan]*len(df_local), index=df_local.index, name=sec))
        else:
            # convert to numeric (columns are tuples) and take row-wise mean
            sect = df_local[cols].astype(float).mean(axis=1)
            rows.append(sect.rename(sec))
    if not rows:
        return pd.DataFrame(index=df_local.index)
    return pd.concat(rows, axis=1)

# ---------- load dataset ----------
st.sidebar.header('Upload dataset (CSV with two header rows: category row, question row)')
uploaded_file = st.sidebar.file_uploader('Upload your CSV', type=['csv'])

if uploaded_file is None:
    st.info('Please upload the CSV (two header rows) using the sidebar to proceed.')
    st.stop()

df = load_csv_2row_header(uploaded_file)
if df is None or df.shape[0] == 0:
    st.error('Failed to load CSV or file is empty.')
    st.stop()

# capture original MultiIndex columns (tuples)
cols = list(df.columns)
normalized_cols = [(normalize_text(a), normalize_text(b)) for (a,b) in cols]

# ---------- identify metadata columns ----------
metadata_names = ['Region', 'Function', 'Level', 'Tenure', 'Tenure in redBus']
metadata_cols = {}  # mapping normalized name -> original col tuple

# prefer second-level match (subcategory row)
for orig, norm in zip(cols, normalized_cols):
    lvl0, lvl1 = norm
    if lvl1 in metadata_names:
        metadata_cols[lvl1] = orig

# fallback top-level match
for orig, norm in zip(cols, normalized_cols):
    lvl0, lvl1 = norm
    if lvl0 in metadata_names and lvl0 not in metadata_cols:
        metadata_cols[lvl0] = orig

# ---------- detect open-text feedback columns (exclude from numeric calculations) ----------
# known open-text labels (normalized second-level)
open_text_labels = {
    normalize_text('What do you like about working with redBus?'),
    normalize_text('What can redBus do to make this a better place to work?')
}
open_text_cols = []
for orig, norm in zip(cols, normalized_cols):
    lvl0, lvl1 = norm
    if lvl1 in open_text_labels or lvl0 in open_text_labels:
        open_text_cols.append(orig)

# ---------- identify numeric survey columns ----------
# include columns where normalized second-level contains a colon (these are the question columns)
possible_numeric_cols = []
for orig, norm in zip(cols, normalized_cols):
    lvl0, lvl1 = norm
    if ':' in lvl1 and orig not in open_text_cols and orig not in metadata_cols.values():
        possible_numeric_cols.append(orig)

# Also allow other columns that look numeric (e.g., Overall Engagement Score) — include only if majority are numeric
extra_numeric = []
for orig, norm in zip(cols, normalized_cols):
    if orig in possible_numeric_cols or orig in open_text_cols or orig in metadata_cols.values():
        continue
    # sample and test numeric parseability
    sample = df[orig].dropna().astype(str).head(200).tolist()
    if not sample:
        continue
    parsed = [pd.to_numeric(s.strip().rstrip('%'), errors='coerce') for s in sample if str(s).strip()!='']
    if len(parsed) > 0 and sum([1 for x in parsed if not pd.isna(x)]) >= max(1, len(parsed)//2):
        extra_numeric.append(orig)
possible_numeric_cols += extra_numeric

# ---------- coerce numeric values (strip % and coerce) ----------
clean = df.copy()
for col in possible_numeric_cols:
    clean[col] = clean[col].astype(str).str.strip().str.rstrip('%').replace({'nan':'', 'None':''})
    clean[col] = pd.to_numeric(clean[col], errors='coerce')

# ---------- build section_map: section -> list of column tuples ----------
section_map = {}
for orig, norm in zip(cols, normalized_cols):
    if orig not in possible_numeric_cols:
        continue
    sec = section_name_from_tuple(norm)
    section_map.setdefault(sec, []).append(orig)

# friendly display name map (question readable labels)
display_map = {}
for col in possible_numeric_cols:
    disp = normalize_text(col[1])
    if ':' in disp:
        disp = disp.split(':',1)[1].strip()
    display_map[col] = disp
reverse_map = {}
for orig, disp in display_map.items():
    reverse_map.setdefault(disp, []).append(orig)

# ---------- Sidebar: Filters ----------
st.sidebar.header('Filters')

# Region filter
region_col = metadata_cols.get('Region', None)
if region_col is None:
    region_col = next((c for c, n in zip(cols, normalized_cols) if n[0] == 'Region'), None)

if region_col:
    region_vals = sorted(clean[region_col].dropna().astype(str).unique().tolist())
    st.sidebar.markdown('**Region (controls whole dashboard)**')
    selected_region = st.sidebar.multiselect('Select Region(s)', options=region_vals, default=region_vals)
else:
    selected_region = None
    st.sidebar.warning('Region column not found — region comparison unavailable')

# Other filters: Function/Level/Tenure (filters only)
other_filters = {}
with st.sidebar.expander('Other filters (Function / Level / Tenure)', expanded=False):
    for m in ['Function', 'Level', 'Tenure', 'Tenure in redBus']:
        col = metadata_cols.get(m, None)
        if col is None:
            col = next((c for c, n in zip(cols, normalized_cols) if n[0] == m or n[1] == m), None)
        if col is not None:
            vals = sorted(clean[col].dropna().astype(str).unique().tolist())
            sel = st.multiselect(f'Filter by {m}', options=vals, default=None)
            if sel:
                other_filters[col] = sel

st.sidebar.markdown('---')
show_diag = st.sidebar.checkbox('Show header diagnostics', value=False)

# ---------- compute base_filtered (apply non-region filters only) ----------
base_filtered = clean.copy()
for k, v in other_filters.items():
    base_filtered = base_filtered[base_filtered[k].astype(str).isin(v)]

# overall averages computed from base_filtered using exactly possible_numeric_cols
overall_avg = base_filtered[possible_numeric_cols].mean().round(2) if possible_numeric_cols else pd.Series(dtype=float)

# apply region selection to create filtered dataset used for visual comparison
filtered = base_filtered.copy()
if region_col and selected_region:
    filtered = filtered[filtered[region_col].astype(str).isin(selected_region)]

# ---------- Comparison controls ----------
st.sidebar.header('Comparison controls (Region only)')
comp_regions = selected_region if (region_col and selected_region) else (sorted(base_filtered[region_col].dropna().astype(str).unique().tolist()) if region_col else [])

granularity = st.sidebar.radio('Granularity to compare', options=['Section', 'Question'], index=0)
st.sidebar.header('Metrics to display')
top_n = st.sidebar.slider('Top N metrics when none explicitly selected', min_value=3, max_value=min(25, max(6, len(possible_numeric_cols))), value=6)

if granularity == 'Section':
    section_options = sorted(list(section_map.keys()))
    default_sections = section_options[:6] if section_options else []
    selected_sections = st.sidebar.multiselect('Select sections (leave empty = top sections)', options=section_options, default=default_sections)
else:
    metric_options = [display_map[c] for c in possible_numeric_cols]
    default_metrics_display = metric_options[:6]
    selected_metrics_display = st.sidebar.multiselect('Select questions/metrics to display (leave empty = top metrics)', options=metric_options, default=default_metrics_display)
    selected_metrics = [reverse_map[d][0] for d in selected_metrics_display] if selected_metrics_display else []

st.sidebar.header('Chart options')
show_overall_line = st.sidebar.checkbox('Show overall dashed lines (optional)', value=False)

# ---------- diagnostics ----------
if show_diag:
    st.sidebar.markdown('### Header diagnostics')
    diag = []
    for orig, norm in zip(cols, normalized_cols):
        diag.append({
            'orig_tuple': orig,
            'normalized': norm,
            'included_numeric': orig in possible_numeric_cols,
            'open_text': orig in open_text_cols,
            'metadata': orig in metadata_cols.values()
        })
    st.sidebar.write(pd.DataFrame(diag))
    st.sidebar.write('Sections discovered:')
    st.sidebar.write(list(section_map.keys()))
    st.sidebar.write('Numeric question count:', len(possible_numeric_cols))
    st.sidebar.markdown('---')

# ---------- Main layout ----------
st.header('Overview')
col_kpis, _ = st.columns([1, 3])
mean_of_questions = overall_avg.mean().round(2) if not overall_avg.empty else np.nan
col_kpis.metric('Average survey score (overall questions)', f'{mean_of_questions} %' if not np.isnan(mean_of_questions) else 'N/A')
col_kpis.write('Respondents (after filters): ' + str(filtered.shape[0]))

st.subheader('Region comparison')

# prepare viz_df limited to comp_regions
viz_df = filtered.copy()
if region_col and comp_regions:
    viz_df = viz_df[viz_df[region_col].astype(str).isin(comp_regions)]

selected_groups_order = comp_regions if comp_regions else (sorted(viz_df[region_col].dropna().astype(str).unique().tolist()) if region_col else [])

# ---------- Section granularity ----------
if granularity == 'Section':
    sec_df = compute_section_means_df(viz_df, section_map)
    sec_df = sec_df.reindex(viz_df.index)
    if region_col in viz_df.columns:
        sec_df['__region'] = viz_df[region_col].astype(str).values
    else:
        sec_df['__region'] = np.nan

    try:
        agg = sec_df.groupby('__region').mean().round(2)
    except Exception:
        agg = pd.DataFrame(columns=sec_df.columns).set_index(pd.Index([], name='__region'))

    if selected_groups_order:
        for g in selected_groups_order:
            if g not in agg.index:
                agg.loc[g] = [np.nan] * agg.shape[1]
        agg = agg.reindex(selected_groups_order)

    if agg.shape[0] == 0:
        st.write('No data available for selected regions/filters.')
    else:
        if selected_sections and len(selected_sections) > 0:
            top_sections = selected_sections
        else:
            overall_section_means = compute_section_means_df(base_filtered, section_map).mean(axis=0).round(2)
            top_sections = overall_section_means.sort_values(ascending=False).head(top_n).index.tolist()

        display = agg[top_sections].reset_index().rename(columns={'__region': 'Region'})
        overall_section_vals = compute_section_means_df(base_filtered, section_map).mean(axis=0).round(2)
        overall_row = {'Region': 'Overall'}
        for sec in top_sections:
            overall_row[sec] = overall_section_vals.get(sec, np.nan)
        display_with_overall = pd.concat([display, pd.DataFrame([overall_row])], ignore_index=True)
        readable = display_with_overall.where(pd.notna(display_with_overall), None)

        st.write('Table: average score per section per region (Overall row appended)')
        st.dataframe(readable)

        # plotting
        melt = display_with_overall.melt(id_vars=['Region'], value_vars=top_sections, var_name='Section', value_name='Score')
        groups_present = [g for g in selected_groups_order if g != 'Overall']
        groups_order = groups_present + ['Overall'] if 'Overall' in display_with_overall['Region'].astype(str).unique().tolist() else groups_present
        color_map = {'Overall': '#0b62ff'} if 'Overall' in groups_order else None

        fig = px.bar(
            melt,
            x='Section',
            y='Score',
            color='Region',
            barmode='group',
            category_orders={'Region': groups_order} if groups_order else None,
            color_discrete_map=color_map if color_map else None,
            title=f'Region comparison across sections (Overall included)',
        )
        fig.update_layout(height=620, bargap=0.18, legend=dict(title='Region', orientation='v', x=1.02, y=0.95), margin=dict(l=60, r=220, t=80, b=160))
        fig.update_xaxes(tickangle=-35, automargin=True)
        fig.update_traces(texttemplate=None, textposition=None)
        if show_overall_line:
            for sec in top_sections:
                val = overall_section_vals.get(sec, np.nan)
                if not np.isnan(val):
                    fig.add_hline(y=float(val), line_dash='dash')
        st.plotly_chart(fig, use_container_width=True)

# ---------- Question granularity ----------
else:
    if 'selected_metrics' in locals() and selected_metrics and len(selected_metrics) > 0:
        metrics_to_plot = selected_metrics
    else:
        table_overall = overall_avg.reset_index() if not overall_avg.empty else pd.DataFrame(columns=['question','overall_avg'])
        if not table_overall.empty:
            table_overall.columns = ['question', 'overall_avg']
            metrics_to_plot = table_overall.sort_values('overall_avg', ascending=False).head(top_n)['question'].tolist()
        else:
            metrics_to_plot = []

    if not metrics_to_plot:
        st.write('No numeric metrics available to plot.')
    else:
        # compute region means for selected metrics
        try:
            grp = viz_df.groupby(viz_df[region_col].astype(str))[metrics_to_plot].mean().round(2).reset_index()
        except Exception:
            grp = pd.DataFrame(columns=[region_col] + metrics_to_plot)

        if selected_groups_order:
            for g in selected_groups_order:
                if g not in grp[region_col].astype(str).tolist():
                    missing_row = {region_col: g}
                    for q in metrics_to_plot:
                        missing_row[q] = np.nan
                    grp = pd.concat([grp, pd.DataFrame([missing_row])], ignore_index=True)
            grp[region_col] = grp[region_col].astype(str)
            grp = grp.set_index(region_col).reindex(selected_groups_order).reset_index()

        overall_row = {region_col: 'Overall'}
        for q in metrics_to_plot:
            overall_row[q] = float(overall_avg.get(q, np.nan))
        grp_with_overall = pd.concat([grp, pd.DataFrame([overall_row])], ignore_index=True)

        rename_map = {q: display_map[q] for q in metrics_to_plot}
        display_table = grp_with_overall.rename(columns=rename_map).where(pd.notna(grp_with_overall), None)
        st.write('Region averages across selected questions (Overall row appended):')
        st.dataframe(display_table)

        # plotting
        melt = grp_with_overall.melt(id_vars=[region_col], value_vars=metrics_to_plot, var_name='Question', value_name='Score')
        melt['Question'] = melt['Question'].map(lambda x: display_map.get(x, normalize_text(x[1]) if isinstance(x, tuple) else str(x)))

        groups_present = [g for g in selected_groups_order if g != 'Overall']
        groups_order = groups_present + ['Overall'] if 'Overall' in grp_with_overall[region_col].astype(str).unique().tolist() else groups_present
        color_map = {'Overall': '#0b62ff'} if 'Overall' in groups_order else None

        fig = px.bar(
            melt,
            x='Question',
            y='Score',
            color=region_col,
            barmode='group',
            category_orders={region_col: groups_order} if groups_order else None,
            color_discrete_map=color_map if color_map else None,
            title=f'Region comparison across selected questions (Overall included)',
        )
        fig.update_layout(height=620, bargap=0.18, legend=dict(title='Region', orientation='v', x=1.02, y=0.95), margin=dict(l=60, r=220, t=80, b=160))
        fig.update_xaxes(tickangle=-35, automargin=True)
        fig.update_traces(texttemplate=None, textposition=None)

        if show_overall_line:
            for q in metrics_to_plot:
                val = overall_avg.get(q, np.nan)
                if not np.isnan(val):
                    fig.add_hline(y=float(val), line_dash='dash')

        st.plotly_chart(fig, use_container_width=True)

# ---------- Drilldown & metadata breakouts (distribution removed) ----------
st.markdown('---')
st.subheader('Question drilldown (metadata breakouts)')

drill_options = ['(none)'] + [display_map[c] for c in possible_numeric_cols]
q_for_drill_display = st.selectbox('Pick a question for drilldown (optional)', options=drill_options, index=0)
if q_for_drill_display and q_for_drill_display != '(none)':
    originals = reverse_map.get(q_for_drill_display, [])
    if not originals:
        st.error('Could not map selected display label to source column.')
    else:
        q_col = originals[0]
        st.write('Question: ' + display_map[q_col])
        # show averages by metadata columns (no histogram)
        for mname, col in metadata_cols.items():
            if col in filtered.columns:
                st.write(f'Average {display_map[q_col]} by {mname}')
                st.dataframe(filtered.groupby(filtered[col].astype(str))[q_col].mean().round(2).reset_index().sort_values(q_col, ascending=False))

# ---------- Two text-columns: scrollable viewers (region-agnostic base_filtered) ----------
st.markdown('---')
st.subheader('Open-text feedback')

col1, col2 = st.columns(2)
col1_name_norm = normalize_text('What do you like about working with redBus?')
col2_name_norm = normalize_text('What can redBus do to make this a better place to work?')

# find actual tuples corresponding to these labels
col1_tuple = next((c for c, n in zip(cols, normalized_cols) if n[1] == col1_name_norm or n[0] == col1_name_norm), None)
col2_tuple = next((c for c, n in zip(cols, normalized_cols) if n[1] == col2_name_norm or n[0] == col2_name_norm), None)

if col1_tuple:
    with col1:
        st.write('What do you like about working with redBus?')
        html = render_scrollable_text_list(base_filtered[col1_tuple].tolist(), height_px=300)
        st.markdown(html, unsafe_allow_html=True)
else:
    with col1:
        st.write('What do you like about working with redBus?')
        st.info('Column not found in dataset')

if col2_tuple:
    with col2:
        st.write('What can redBus do to make this a better place to work?')
        html = render_scrollable_text_list(base_filtered[col2_tuple].tolist(), height_px=300)
        st.markdown(html, unsafe_allow_html=True)
else:
    with col2:
        st.write('What can redBus do to make this a better place to work?')
        st.info('Column not found in dataset')

# ---------- Export ----------
st.sidebar.header('Export')
if st.sidebar.button('Download aggregated by region as CSV'):
    out = None
    if granularity == 'Section':
        sec_df_all = compute_section_means_df(base_filtered, section_map)
        if region_col in base_filtered.columns:
            sec_df_all = sec_df_all.assign(**{ 'Region': base_filtered[region_col].astype(str).values })
            out = sec_df_all.groupby('Region').mean().round(2).reset_index()
        else:
            sec_df_all['Region'] = np.nan
            out = sec_df_all.groupby('Region').mean().round(2).reset_index()
        if comp_regions:
            out = out.set_index('Region').reindex(comp_regions).reset_index()
        overall_section_vals = compute_section_means_df(base_filtered, section_map).mean(axis=0).round(2)
        overall_row = {'Region': 'Overall'}
        for sec in out.columns[1:]:
            overall_row[sec] = overall_section_vals.get(sec, np.nan)
        out = pd.concat([out, pd.DataFrame([overall_row])], ignore_index=True)
    else:
        if 'selected_metrics' in locals() and selected_metrics and len(selected_metrics) > 0:
            metrics_to_export = selected_metrics
        else:
            table_overall = overall_avg.reset_index() if not overall_avg.empty else pd.DataFrame(columns=['question','overall_avg'])
            if not table_overall.empty:
                table_overall.columns = ['question', 'overall_avg']
                metrics_to_export = table_overall.sort_values('overall_avg', ascending=False).head(top_n)['question'].tolist()
            else:
                metrics_to_export = []
        if metrics_to_export:
            out = base_filtered.groupby(base_filtered[region_col].astype(str))[metrics_to_export].mean().round(2).reset_index()
            if comp_regions:
                out = out.set_index(region_col).reindex(comp_regions).reset_index()
        else:
            out = pd.DataFrame()
        overall_row = {region_col: 'Overall'}
        for q in metrics_to_export:
            overall_row[q] = float(overall_avg.get(q, np.nan))
        if not out.empty:
            out = pd.concat([out, pd.DataFrame([overall_row])], ignore_index=True)
        else:
            out = pd.DataFrame([overall_row])

    if out is not None and out.shape[0] > 0:
        csv = out.to_csv(index=False).encode('utf-8')
        st.sidebar.download_button('Download CSV', data=csv, file_name='aggregated_by_region.csv')
    else:
        st.sidebar.error('No aggregated data to export')

st.sidebar.markdown('---')
st.sidebar.caption('Region filter controls comparisons. Function/Level/Tenure are filters only. Overall numbers are computed ignoring Region selection and only from question columns (second-level headers containing ":").')
