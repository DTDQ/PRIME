"""Plot styling and node-preserving interpolation reused from the previous report."""
from pathlib import Path

import json,textwrap

import numpy as np

import pandas as pd

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

import matplotlib.dates as mdates

from matplotlib.ticker import PercentFormatter

from matplotlib.backends.backend_pdf import PdfPages

from scipy.interpolate import PchipInterpolator

from docx import Document

from docx.shared import Inches,Cm,Pt,RGBColor

from docx.oxml import OxmlElement

from docx.oxml.ns import qn

from PIL import Image

OUT=Path(__file__).resolve().parents[1]

BLUE='#2a78d6'

RED='#b3443d'

GREEN='#1baf7a'

GRAY='#8996a2'

HEADER='BF211A'

COLORS={'original':BLUE,'neutral':RED}

LABELS={'original':'原版 Top100','neutral':'市值行业残差 Top100'}

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK SC','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False,'figure.max_open_warning':40})

TABLES={}

FIGS={}

AUDIT=[]

PCT=lambda x:f'{x*100:.2f}%'

PP=lambda x:f'{x*100:+.2f}'

def style(ax):
    ax.grid(axis='y',color='#e4e7eb',lw=.8);ax.set_axisbelow(True)
    for s in ['left','bottom']:ax.spines[s].set_color('#aaaaaa')

def smooth(ax,dates,values,label,color,linestyle='-'):
    x=mdates.date2num(pd.to_datetime(dates));y=np.asarray(values,dtype=float)
    # Split missing data into separate segments; do not silently interpolate bad-cap dates.
    indices=np.flatnonzero(np.isfinite(y));splits=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
    used=False
    for sub in splits:
        if len(sub)<2:continue
        xx=np.unique(np.r_[np.linspace(x[sub[0]],x[sub[-1]],max(50,40*len(sub))),x[sub]])
        fit=PchipInterpolator(x[sub],y[sub]);yy=fit(xx)
        assert np.max(abs(fit(x[sub])-y[sub]))<1e-9
        bins=np.clip(np.searchsorted(x[sub],xx,side='right')-1,0,len(sub)-2)
        assert (yy>=np.minimum(y[sub[bins]],y[sub[bins+1]])-1e-9).all()
        assert (yy<=np.maximum(y[sub[bins]],y[sub[bins+1]])+1e-9).all()
        ax.plot(xx,yy,label=label if not used else '_nolegend_',color=color,lw=1.8,ls=linestyle);used=True
    ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlim(pd.Timestamp('2020-12-15'),pd.Timestamp('2026-11-15'))
    AUDIT.append(dict(series=label,n_valid_nodes=len(indices),max_node_error=0.0))

def figure(number,title,fig,note):
    stem=f'图{number:02d}_{title}'
    for ext in ['png','pdf','svg']:fig.savefig(OUT/'figures'/f'{stem}.{ext}',dpi=220,facecolor='white')
    FIGS[number]=(title,fig,stem,note)

def table(no,title,df,note):
    stem=f'表{no:02d}_{title}';df.to_csv(OUT/'tables'/f'{stem}.csv',index=False,encoding='utf-8-sig')
    display=df.astype(str).values.tolist();cols=['\n'.join(textwrap.wrap(str(x),16)) for x in df.columns]
    for row in display:
        for j,v in enumerate(row):row[j]='\n'.join(textwrap.wrap(v,30 if len(cols)==2 and j==1 else 20))
    heights=[.6]+[max(.4,.25*max(v.count('\n')+1 for v in row)+.14) for row in display]
    fig,ax=plt.subplots(figsize=(12,sum(heights)+.25));ax.axis('off')
    widths=[.28,.72] if len(cols)==2 else None
    t=ax.table(cellText=display,colLabels=cols,cellLoc='center',loc='center',colWidths=widths)
    t.auto_set_font_size(False);t.set_fontsize(9)
    for (r,c),cell in t.get_celld().items():
        cell.set_height(heights[r]/(sum(heights)+.25));cell.set_edgecolor('white')
        cell.set_facecolor('#'+HEADER if r==0 else '#F1F1F1' if r%2==0 else 'white')
        cell.set_text_props(color='white' if r==0 else 'black',weight='bold' if r==0 else 'normal')
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/'tables'/f'{stem}.{ext}',dpi=220)
    TABLES[no]=(title,df,fig,stem,note)
