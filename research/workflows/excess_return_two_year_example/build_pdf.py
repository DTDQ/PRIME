"""A three-page Chinese explanation of cumulative excess return definitions."""
from pathlib import Path
from decimal import Decimal as D
import json, unicodedata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfReader

OUT=Path(__file__).resolve().parents[1]
PDF=OUT/'累计超额收益计算过程_两年详细示例.pdf'
BLUE='#2a78d6';GREEN='#1baf7a';RED='#b3443d';DARK='#243446';GRAY='#657382'
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],
    'axes.unicode_minus':False,'font.size':11,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False})
W,H=8.2677,11.6929

def wrap(text,limit):
    lines=[]
    for paragraph in text.split('\n'):
        line='';width=0
        for ch in paragraph:
            n=1 if unicodedata.east_asian_width(ch) in 'WF' else .56
            if width+n>limit and line and ch in '，。；：！？、）”》':
                lines.append(line+ch);line='';width=0
                continue
            if width+n>limit and line:lines.append(line);line='';width=0
            line+=ch;width+=n
        if line or not paragraph:lines.append(line)
    return lines

def text(fig,x,y,s,size=11,color=DARK,weight='normal',ha='left'):
    return fig.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va='top')

def paragraph(fig,y,s,size=11,color=DARK):
    lines=wrap(s,44*11/size)
    for line in lines:
        text(fig,.075,y,line,size,color);y-=size*1.65/(H*72)
    return y-.012

def section(fig,y,s):
    text(fig,.075,y,s,13,BLUE,'bold')
    return y-.035

def box(fig,y,lines,height=.08):
    fig.patches.append(Rectangle((.075,y-height),.85,height,transform=fig.transFigure,
        facecolor='#edf4fc',edgecolor='none',zorder=-1))
    top=y-.015
    for line in lines:
        text(fig,.095,top,line,11,DARK);top-=.025
    return y-height-.02

def table(fig,y,headers,rows,widths=None,row_h=.039,fontsize=10):
    widths=widths or [1/len(headers)]*len(headers)
    allrows=[headers]+rows
    for r,values in enumerate(allrows):
        x=.075
        for value,width in zip(values,widths):
            w=.85*width
            face=BLUE if r==0 else '#f0f3f6' if r%2==0 else '#ffffff'
            fig.patches.append(Rectangle((x,y-row_h),w,row_h,transform=fig.transFigure,
                facecolor=face,edgecolor='#ffffff',linewidth=1,zorder=-1))
            lines=wrap(str(value),max(5,w*W*72/fontsize*.90))
            yy=y-row_h/2+(len(lines)*fontsize*1.25/(H*72))/2
            for line in lines:
                text(fig,x+w/2,yy,line,fontsize,'white' if r==0 else DARK,'bold' if r==0 else 'normal','center')
                yy-=fontsize*1.25/(H*72)
            x+=w
        y-=row_h
    return y-.02

def page(title,subtitle,number):
    fig=plt.figure(figsize=(W,H),facecolor='white')
    text(fig,.075,.95,'计算口径说明 · 两年假设示例',9,GRAY)
    text(fig,.075,.91,title,21,DARK,'bold')
    text(fig,.075,.86,subtitle,10,GRAY)
    fig.lines.append(plt.Line2D([.075,.925],[.835,.835],transform=fig.transFigure,color='#d8e0e8',lw=1))
    text(fig,.075,.045,'仅用于解释计算方法；不包含真实策略回测数据。',8,GRAY)
    text(fig,.925,.045,f'{number} / 3',8,GRAY,ha='right')
    return fig

def main():
    # Exact arithmetic checks, independently of formatting and graph drawing.
    p0=b0=D(100);p1=p0*(1+D('.20'));b1=b0
    p2=p1*(1+D('.30'));b2=b1*(1+D('.35'))
    annual_sum=(D('.20')+(D('.30')-D('.35')))*100
    gap=((p2/p0-1)-(b2/b0-1))*100
    relative=(p2/b2-1)*100
    assert (p1,b1,p2,b2)==(D(120),D(100),D(156),D(135))
    assert annual_sum==15 and gap==21 and relative.quantize(D('.01'))==D('15.56')
    assert (p2-b2)-(p1-b1)==1 and D(20)*D('.30')+D(100)*(D('.30')-D('.35'))==1

    pages=[]
    fig=page('累计超额收益的计算过程','从同样的100元出发，为什么第二年跑输了，累计收益差却能上升？',1)
    y=section(fig,.805,'1. 两个账户从同样的起点开始')
    y=paragraph(fig,y,'策略组合和指数基准各投入100元。两年内不追加本金、不取款，暂不考虑交易费用。以下收益率均为假设。')
    y=table(fig,y,['年份','组合收益率','基准收益率','当年超额'],[
        ['第一年','＋20%','0%','＋20个百分点'],['第二年','＋30%','＋35%','−5个百分点']],row_h=.038)
    y=section(fig,y-.004,'2. 第一年结束：组合领先20元')
    y=box(fig,y,['组合：100 ×（1＋20%）＝120元','基准：100 ×（1＋0%）＝100元'],height=.073)
    y=paragraph(fig,y,'第一年组合跑赢20个百分点，账户金额也多了20元。由于双方最初本金相同，这时两种比较看起来一致。',10.5)
    y=section(fig,y-.003,'3. 第二年：先分清收益率和赚到的钱')
    y=table(fig,y,['第二年的计算','策略组合','指数基准'],[
        ['年初账户金额','120元','100元'],['当年收益率','30%','35%'],
        ['当年赚到的钱','120 × 30%＝36元','100 × 35%＝35元'],['年末账户金额','156元','135元']],
        widths=[.32,.34,.34],row_h=.035,fontsize=9.5)
    y=paragraph(fig,y,'比较收益率：30% − 35%＝−5个百分点，组合跑输了。\n比较新增金额：36 − 35＝＋1元，组合却多赚了1元。',10.5)
    assert y>.055,y
    pages.append(fig)

    fig=page('较大的本金，如何扩大金额差？','收益率衡量每单位本金的回报；赚到的钱还取决于投入本金的大小。',2)
    y=paragraph(fig,.805,'第二年开始时，组合有120元，基准有100元。\n将组合本金拆成共同的100元，以及上一年多赚的20元。')
    y=table(fig,y,['本金部分','组合第二年赚','基准第二年赚','金额差'],[
        ['共同的100元','100 × 30%＝30元','100 × 35%＝35元','−5元'],
        ['组合额外的20元','20 × 30%＝6元','无这部分本金','＋6元'],
        ['合计','36元','35元','＋1元']],widths=[.24,.30,.30,.16],row_h=.039,fontsize=9.5)
    y=box(fig,y,['第二年末的金额差：原先20元 ＋ 多赚6元 − 少赚5元 ＝ 21元'],height=.058)
    y=paragraph(fig,y,'原先形成的领先本金继续产生收益，使账户金额差从20元扩大到21元。这不代表第二年的收益率跑赢了基准。')
    y=section(fig,y,'算法一：把每年的超额收益率逐年相加')
    y=paragraph(fig,y,'每年先算“组合当年收益率 − 基准当年收益率”，然后直接求和。')
    y=box(fig,y,['第一年：20% − 0%＝＋20个百分点','第二年：30% − 35%＝−5个百分点','两年累计和：20 − 5＝15个百分点'],height=.099)
    y=section(fig,y,'算法二：先各自计算复利，再求累计收益差')
    y=box(fig,y,['组合两年累计收益：156 ÷ 100 − 1＝56%','基准两年累计收益：135 ÷ 100 − 1＝35%','两年累计收益差：56% − 35%＝21个百分点'],height=.099)
    y=paragraph(fig,y,'之前图中的累计收益差由20升至21个百分点；它与年度超额累计和15个百分点，是不同指标。',10.5)
    assert y>.055,y
    pages.append(fig)

    fig=page('相对净值，以及三种口径的对照','同一组收益数据，可以生成方向不同的曲线；必须先明确曲线定义。',3)
    y=section(fig,.805,'算法三：组合净值 ÷ 基准净值 − 1')
    y=box(fig,y,['第一年末：120 ÷ 100 − 1＝20%','第二年末：156 ÷ 135 − 1≈15.56%'],height=.073)
    y=paragraph(fig,y,'相对净值超额从20%下降到15.56%，体现第二年跑输了。它使用比例复合，同样不是逐年超额的简单相加。',10.5)
    y=table(fig,y,['指标','第一年末／第一年','第二年末／第二年'],[
        ['当年收益率差','＋20个百分点','−5个百分点'],
        ['年度超额累计和','20个百分点','15个百分点'],
        ['累计收益差（之前图的算法）','20个百分点','21个百分点'],
        ['相对净值超额','20%','15.56%']],widths=[.46,.27,.27],row_h=.033,fontsize=9)
    text(fig,.075,y-.003,'三种累计指标的走势',12,BLUE,'bold')
    plot_top=y-.05;plot_height=.135;plot_bottom=plot_top-plot_height
    for j,(title,values,color,unit) in enumerate([
        ('年度超额累计和',[0,20,15],RED,'百分点'),
        ('累计收益差',[0,20,21],BLUE,'百分点'),
        ('相对净值超额',[0,20,float(relative)],GREEN,'%')]):
        ax=fig.add_axes([.10+j*.285,plot_bottom,.215,plot_height])
        ax.plot([0,1,2],values,color=color,lw=1.9,marker='o',ms=4)
        ax.set_xlim(-.1,2.2);ax.set_ylim(0,27);ax.set_xticks([0,1,2],['起点','一年末','两年末'],fontsize=8)
        ax.set_yticks([0,10,20]);ax.tick_params(axis='y',labelsize=8)
        ax.set_title(title,fontsize=9.5,color=color,pad=6);ax.set_ylabel(unit,fontsize=8)
        ax.grid(axis='y',color='#e4e7eb');ax.set_axisbelow(True)
        ax.annotate(f'{values[-1]:.2f}' if j==2 else str(values[-1]),(2,values[-1]),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9,color=color,fontweight='bold')
        for spine in ['left','bottom']:ax.spines[spine].set_color('#adb7c1')
    y=plot_bottom-.055
    y=section(fig,y,'读实际回测图时，还要核对什么？')
    y=paragraph(fig,y,'先确认累计起点与公式，再确认毛收益还是扣费收益、自然年还是信号年。双方必须使用一致的起止日期与费用口径。',10)
    y=paragraph(fig,y,'要判断某一年是否跑赢，应分别用各自的年初净值作分母，计算当年收益率后再比较。账户金额差扩大，不能直接替代这个判断。',10)
    assert y>.055,y
    pages.append(fig)

    with PdfPages(PDF,metadata={'Title':'累计超额收益计算过程：两年详细示例','Subject':'年度超额累计和、累计收益差和相对净值的区别','Author':'计算示例说明'}) as pdf:
        for fig in pages:pdf.savefig(fig)
    for fig in pages:plt.close(fig)
    reader=PdfReader(PDF);assert len(reader.pages)==3
    extracted='\n'.join(p.extract_text() or '' for p in reader.pages)
    for token in ['156','135','15.56','累计收益差','相对净值','21个百分点','15个百分点']:
        assert token in extracted,token
    assert all(len(p.extract_text() or '')>150 for p in reader.pages)
    result={'status':'PASS','pages':3,'arithmetic_verified':True,'searchable_chinese_text':True,
        'year2_portfolio_value':str(p2),'year2_benchmark_value':str(b2),
        'annual_excess_sum_pp':str(annual_sum),'cumulative_return_gap_pp':str(gap),
        'relative_nav_excess_percent':str(relative.quantize(D('.01'))),'text_characters':len(extracted)}
    (OUT/'校验结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2));print(PDF)

if __name__=='__main__':main()
