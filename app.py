# streamlit_dashboard_app.py
# redPulse Survey Dashboard - Region-only comparison
# Theme: inherit Streamlit's original theme (no forced white background)
# Other behaviors retained:
# - overall computed ignoring Region selection (so Overall remains constant)
# - Function/Level/Tenure are filters only
# - show None (NaN) for regions with no responses under current filters
# - scrollable viewers for two open-text feedback columns
#
# Run:
#   pip install streamlit pandas numpy plotly
#   streamlit run streamlit_dashboard_app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from html import escape

st.set_page_config(page_title='redPulse Survey Dashboard', layout='wide')
st.title('redPulse — Survey dashboard (Region comparison)')

# ---------- helpers ----------
@st.cache_data
def load_csv(uploaded_file):
    try:
        return pd.read_csv(uploaded_file, encoding='utf-8')
    except Exception:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding='latin1')

def display_label(col_name: str) -> str:
    if ':' in col_name:
        return col_name.split(':', 1)[1].strip()
    return col_name

def compute_section_means_df(df: pd.DataFrame, sections_map: dict) -> pd.DataFrame:
    """Per-respondent section means, columns=sections."""
    rows = []
    for sec, cols in sections_map.items():
        if len(cols) == 0:
            rows.append(pd.Series([np.nan] * len(df), index=df.index, name=sec))
        else:
            sec_mean = df[cols].mean(axis=1)
            rows.append(sec_mean.rename(sec))
    if not rows:
        return pd.DataFrame(index=df.index)
    sect_df = pd.concat(rows, axis=1)
    return sect_df

def render_scrollable_text_list(responses, height_px=300):
    """Return HTML for a scrollable list of responses; styling is neutral so it works with Streamlit theme."""
    safe_items = [escape(str(x)) for x in responses if pd.notna(x) and str(x).strip() != '']
    if not safe_items:
        return "<i>No responses</i>"
    html = '<div style="overflow:auto; max-height:%dpx; padding:8px; border:1px solid rgba(128,128,128,0.25); border-radius:4px;">' % height_px
    for i, it in enumerate(safe_items, start=1):
        html += f'<div style="margin-bottom:8px;"><b>{i}.</b> {it}</div>'
    html += '</div>'
    return html

# ---------- load dataset ----------
st.sidebar.header('Upload dataset')
uploaded_file = st.sidebar.file_uploader('Upload your redPulse CSV (first row should be question headers)', type=['csv'])

if uploaded_file is None:
    st.info('Please upload the CSV using the sidebar to proceed.')
    st.stop()

raw = load_csv(uploaded_file)
if raw is None or raw.shape[0] == 0:
    st.error('Failed to load CSV or file is empty.')
    st.stop()

# first row is header text
header_row = raw.iloc[0].fillna('')
data = raw.iloc[1:].reset_index(drop=True).copy()
data.columns = header_row.tolist()
data.columns = [str(c).strip() for c in data.columns]

# ---------- identify metadata and numeric columns ----------
metadata_names = ['Region', 'Function', 'Level', 'Tenure', 'Tenure in redBus']
meta_cols = [c for c in metadata_names if c in data.columns]
if len(meta_cols) < 1:
    meta_cols = list(data.columns[:4])

possible_numeric_cols = []
possible_text_cols = []
for c in data.columns:
    if c in meta_cols:
        continue
    sample = data[c].dropna().astype(str).head(40).tolist()
    pct_like = [s.strip().endswith('%') for s in sample if s.strip() != '']
    if len(pct_like) > 0 and all(pct_like):
        possible_numeric_cols.append(c)
    else:
        nums = [pd.to_numeric(s, errors='coerce') for s in sample if s.strip() != '']
        if len(nums) > 0 and any([not pd.isna(x) for x in nums]):
            possible_numeric_cols.append(c)
        else:
            possible_text_cols.append(c)

# coerce numeric columns
clean = data.copy()
for c in possible_numeric_cols:
    clean[c] = clean[c].astype(str).str.strip().str.rstrip('%').replace({'nan': '', 'None': ''})
    clean[c] = pd.to_numeric(clean[c], errors='coerce')

# section map by prefix
section_map = {}
for c in possible_numeric_cols:
    if ':' in c:
        sec = c.split(':', 1)[0].strip()
    else:
        sec = 'Misc'
    section_map.setdefault(sec, []).append(c)

display_map = {c: display_label(c) for c in possible_numeric_cols}
reverse_map = {}
for k, v in display_map.items():
    reverse_map.setdefault(v, []).append(k)

# ---------- Sidebar filters ----------
st.sidebar.header('Filters')

region_col = 'Region' if 'Region' in clean.columns else None
if region_col:
    region_vals = sorted(clean[region_col].dropna().astype(str).unique().tolist())
    st.sidebar.markdown('**Region (controls whole dashboard)**')
    selected_region = st.sidebar.multiselect('Select Region(s)', options=region_vals, default=region_vals)
else:
    selected_region = None
    st.sidebar.warning('Region column not found in dataset — region-based comparison unavailable')

# other filters (Function/Level/Tenure) as filters only
other_filters = {}
with st.sidebar.expander('Other filters (Function / Level / Tenure)', expanded=False):
    if 'Function' in clean.columns:
        func_vals = sorted(clean['Function'].dropna().astype(str).unique().tolist())
        sel_funcs = st.multiselect('Filter by Function', options=func_vals, default=None)
        if sel_funcs:
            other_filters['Function'] = sel_funcs
    if 'Level' in clean.columns:
        level_vals = sorted(clean['Level'].dropna().astype(str).unique().tolist())
        sel_levels = st.multiselect('Filter by Level', options=level_vals, default=None)
        if sel_levels:
            other_filters['Level'] = sel_levels
    tenure_col = None
    for tname in ['Tenure', 'Tenure in redBus', 'Tenure (yrs)']:
        if tname in clean.columns:
            tenure_col = tname
            break
    if tenure_col:
        tvals = sorted(clean[tenure_col].dropna().astype(str).unique().tolist())
        sel_tenures = st.multiselect(f'Filter by {tenure_col}', options=tvals, default=None)
        if sel_tenures:
            other_filters[tenure_col] = sel_tenures

# ---------- base_filtered: compute overall ignoring Region selection ----------
base_filtered = clean.copy()
for k, v in other_filters.items():
    base_filtered = base_filtered[base_filtered[k].astype(str).isin(v)]

# overall averages from base_filtered (region-agnostic)
overall_avg = base_filtered[possible_numeric_cols].mean().round(1) if possible_numeric_cols else pd.Series()

# apply region selection (and other filters) to build filtered dataset used for visuals
filtered = base_filtered.copy()
if region_col and selected_region:
    filtered = filtered[filtered[region_col].astype(str).isin(selected_region)]

# ---------- Comparison controls (Region only) ----------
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

# ---------- Main layout ----------
st.header('Overview')
col_kpis, _ = st.columns([1, 3])
mean_of_questions = overall_avg.mean().round(1) if not overall_avg.empty else np.nan
col_kpis.metric('Average survey score (overall questions)', f'{mean_of_questions} %' if not np.isnan(mean_of_questions) else 'N/A')
col_kpis.write('Respondents (after filters): ' + str(filtered.shape[0]))

st.subheader('Region comparison')

# prepare viz_df limited to comp_regions (from single Region filter)
viz_df = filtered.copy()
if region_col and comp_regions:
    viz_df = viz_df[viz_df[region_col].astype(str).isin(comp_regions)]

selected_groups_order = comp_regions if comp_regions else (sorted(viz_df[region_col].dropna().astype(str).unique().tolist()) if region_col else [])

# ---------- Section granularity ----------
if granularity == 'Section':
    sec_df = compute_section_means_df(viz_df, section_map)
    sec_df = sec_df.reindex(viz_df.index)
    if region_col in viz_df.columns:
        sec_df[region_col] = viz_df[region_col].astype(str).values
    else:
        sec_df[region_col] = np.nan

    try:
        agg = sec_df.groupby(region_col).mean().round(1)
    except Exception:
        agg = pd.DataFrame(columns=sec_df.columns).set_index(pd.Index([], name=region_col))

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
            overall_section_means = compute_section_means_df(base_filtered, section_map).mean(axis=0).round(1)
            top_sections = overall_section_means.sort_values(ascending=False).head(top_n).index.tolist()

        display = agg[top_sections].reset_index().rename(columns={'index': region_col})
        overall_section_vals = compute_section_means_df(base_filtered, section_map).mean(axis=0).round(1)
        overall_row = {region_col: 'Overall'}
        for sec in top_sections:
            overall_row[sec] = overall_section_vals.get(sec, np.nan)
        overall_df_row = pd.DataFrame([overall_row])
        display_with_overall = pd.concat([display, overall_df_row], ignore_index=True)

        readable = display_with_overall.where(pd.notna(display_with_overall), None)

        st.write('Table: average score per section per region (Overall row appended)')
        st.dataframe(readable)

        melt = display_with_overall.melt(id_vars=[region_col], value_vars=top_sections, var_name='Section', value_name='Score')

        groups_present = [g for g in selected_groups_order if g != 'Overall']
        if 'Overall' in display_with_overall[region_col].astype(str).unique().tolist():
            groups_order = groups_present + ['Overall']
        else:
            groups_order = groups_present

        color_map = {}
        if 'Overall' in groups_order:
            color_map['Overall'] = '#0b62ff'

        fig = px.bar(
            melt,
            x='Section',
            y='Score',
            color=region_col,
            barmode='group',
            category_orders={region_col: groups_order} if groups_order else None,
            color_discrete_map=color_map if color_map else None,
            title=f'Region comparison across sections (Overall included)',
        )
        # do not override theme colors; let Streamlit theme control appearance
        fig.update_layout(height=620, bargap=0.18, legend=dict(title=region_col, orientation='v', x=1.02, y=0.95), margin=dict(l=60, r=220, t=80, b=160))
        fig.update_xaxes(tickangle=-35, automargin=True)
        fig.update_traces(texttemplate=None, textposition=None)

        if show_overall_line:
            for sec in top_sections:
                val = float(overall_section_vals.get(sec, np.nan)) if sec in overall_section_vals.index else None
                if val is not None and not np.isnan(val):
                    fig.add_hline(y=val, line_dash='dash', annotation_text=f'Overall {sec}: {val}', annotation_position='top left')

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
        try:
            grp = viz_df.groupby(viz_df[region_col].astype(str))[metrics_to_plot].mean().round(1).reset_index()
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

        rename_map = {q: display_label(q) for q in metrics_to_plot}
        display_table = grp_with_overall.rename(columns=rename_map).where(pd.notna(grp_with_overall), None)
        st.write('Region averages across selected questions (Overall row appended):')
        st.dataframe(display_table)

        melt = grp_with_overall.melt(id_vars=[region_col], value_vars=metrics_to_plot, var_name='Question', value_name='Score')
        melt['Question'] = melt['Question'].map(lambda x: display_label(x))

        groups_present = [g for g in selected_groups_order if g != 'Overall']
        if 'Overall' in grp_with_overall[region_col].astype(str).unique().tolist():
            groups_order = groups_present + ['Overall']
        else:
            groups_order = groups_present

        color_map = {}
        if 'Overall' in groups_order:
            color_map['Overall'] = '#0b62ff'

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
        fig.update_layout(height=620, bargap=0.18, legend=dict(title=region_col, orientation='v', x=1.02, y=0.95), margin=dict(l=60, r=220, t=80, b=160))
        fig.update_xaxes(tickangle=-35, automargin=True)
        fig.update_traces(texttemplate=None, textposition=None)

        if show_overall_line:
            for q in metrics_to_plot:
                val = float(overall_avg.get(q, np.nan))
                if not np.isnan(val):
                    fig.add_hline(y=val, line_dash='dash', annotation_text=f'Overall {display_label(q)}: {val}', annotation_position='top left')

        st.plotly_chart(fig, use_container_width=True)

# ---------- Drilldown ----------
st.markdown('---')
st.subheader('Question drilldown (distribution and metadata breakouts)')

drill_options = ['(none)'] + [display_map[c] for c in possible_numeric_cols]
q_for_drill_display = st.selectbox('Pick a question for drilldown (optional)', options=drill_options, index=0)
if q_for_drill_display and q_for_drill_display != '(none)':
    originals = reverse_map.get(q_for_drill_display, [])
    if not originals:
        st.error('Could not map selected display label to source column.')
    else:
        q_col = originals[0]
        st.write('Distribution: ' + display_label(q_col))
        fig = px.histogram(filtered, x=q_col, nbins=12, title='Distribution')
        st.plotly_chart(fig, use_container_width=True)
        for m in meta_cols:
            if m in filtered.columns:
                st.write(f'Average {display_label(q_col)} by {m}')
                st.dataframe(filtered.groupby(m)[q_col].mean().round(1).reset_index().sort_values(q_col, ascending=False))

# ---------- Two text-columns: scrollable viewers (region-agnostic base_filtered) ----------
st.markdown('---')
st.subheader('Open-text feedback')

col1, col2 = st.columns(2)
col1_name = 'What do you like about working with redBus?'
col2_name = 'What can redBus do to make this a better place to work?'

if col1_name in base_filtered.columns:
    with col1:
        st.write(col1_name)
        html = render_scrollable_text_list(base_filtered[col1_name].tolist(), height_px=300)
        st.markdown(html, unsafe_allow_html=True)
else:
    with col1:
        st.write(col1_name)
        st.info('Column not found in dataset')

if col2_name in base_filtered.columns:
    with col2:
        st.write(col2_name)
        html = render_scrollable_text_list(base_filtered[col2_name].tolist(), height_px=300)
        st.markdown(html, unsafe_allow_html=True)
else:
    with col2:
        st.write(col2_name)
        st.info('Column not found in dataset')

# ---------- Export ----------
st.sidebar.header('Export')
if st.sidebar.button('Download aggregated by region as CSV'):
    out = None
    if granularity == 'Section':
        sec_df_all = compute_section_means_df(base_filtered, section_map)
        if region_col in base_filtered.columns:
            sec_df_all[region_col] = base_filtered[region_col].astype(str).values
        else:
            sec_df_all[region_col] = np.nan
        out = sec_df_all.groupby(region_col).mean().round(1).reset_index()
        if comp_regions:
            out = out.set_index(region_col).reindex(comp_regions).reset_index()
        overall_section_vals = compute_section_means_df(base_filtered, section_map).mean(axis=0).round(1)
        overall_row = {region_col: 'Overall'}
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
        out = base_filtered.groupby(base_filtered[region_col].astype(str))[metrics_to_export].mean().round(1).reset_index() if metrics_to_export else pd.DataFrame()
        if comp_regions and not out.empty:
            out = out.set_index(region_col).reindex(comp_regions).reset_index()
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
st.sidebar.caption('Region filter controls comparisons. Function/Level/Tenure are filters only (not used for comparisons). Overall numbers are computed ignoring Region selection so they remain stable while you compare regions.')
