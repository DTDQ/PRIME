"""Export the existing charts' actual dense XY vertices; never rerun the backtest."""
from pathlib import Path
from io import BytesIO
import hashlib
import importlib.util
import json
import shutil
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from scipy.interpolate import PchipInterpolator
from openpyxl import Workbook, load_workbook
from openpyxl.chart import ScatterChart, Series, Reference
from openpyxl.chart.axis import ChartLines
from openpyxl.chart.data_source import NumData, NumVal
from openpyxl.chart.label import DataLabel, DataLabelList
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.chart.text import RichText
from openpyxl.drawing.image import Image
from openpyxl.drawing.text import Paragraph, ParagraphProperties, CharacterProperties, RegularTextRun, Font as DrawingFont
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
ORIGINAL = ROOT / 'outputs/report_original3p27_20261030'
CURRENT = ROOT / 'outputs/report_top100_size_only_update_20261030'
READ = lambda p: pd.read_csv(p, float_precision='round_trip')
SHA = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
CONFIGS = [
    dict(no=17, source=ORIGINAL, name='沪深300', keys=['gross', 'benchmark', 'excess'],
         fields=['PRIME（毛）净值', '沪深300指数净值', '毛累计超额（百分点）'],
         legends=['PRIME（毛）', '沪深300 指数', '毛累计超额'], colors=['2A78D6', '898781', '2A78D6']),
    dict(no=18, source=ORIGINAL, name='中证1000', keys=['gross', 'benchmark', 'excess'],
         fields=['PRIME（毛）净值', '中证1000指数净值', '毛累计超额（百分点）'],
         legends=['PRIME（毛）', '中证1000 指数', '毛累计超额'], colors=['2A78D6', '898781', '2A78D6']),
    dict(no=14, source=CURRENT, name='Top100毛净值与基准', keys=['gross', 'net', 'benchmark'],
         fields=['Top-100（毛，零成本）净值', 'Top-100（净，单边15bp）净值', '万得全A净值'],
         legends=['Top-100（毛，零成本）', 'Top-100（净，单边 15bp）', '万得全A'], colors=['2A78D6', '8FB8E8', '1BAF7A']),
    dict(no=15, source=CURRENT, name='Top100毛净累计超额', keys=['gross', 'net'],
         fields=['毛超额（零成本，百分点）', '净超额（单边15bp，百分点）'],
         legends=['毛超额（零成本）', '净超额（单边 15bp）'], colors=['2A78D6', '8FB8E8']),
]


def source_path(c, kind):
    return c['source'] / 'display_data' / f"图{c['no']}_{kind}.csv"


def import_renderer(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def path_geometries(svg):
    """Long paths include every plotted curve and the index excess shading."""
    root = ET.fromstring(svg)
    result = []
    for p in root.iter('{http://www.w3.org/2000/svg}path'):
        style = p.get('style', '')
        d = p.get('d', '')
        if len(d) > 500 and any(color in style.lower() for color in ['#2a78d6', '#8fb8e8', '#1baf7a', '#898781']):
            result.append((style, d))
    return sorted(result)


def reconstruct_figures():
    """Use original rendering functions, but intercept all writes and load saved vertices."""
    figures = {}
    modules = [
        (ORIGINAL, ORIGINAL / 'code/render_wordstyle.py', [17, 18]),
        (CURRENT, CURRENT / 'code/wordstyle_plotting.py', [14, 15]),
    ]
    for i, (source, script, wanted) in enumerate(modules):
        module = import_renderer(script, f'original_plot_{i}')

        def smooth(number, dates, series):
            saved = READ(source / 'display_data' / f'图{number}_平滑展示曲线.csv')
            raw = READ(source / 'display_data' / f'图{number}_真实取样节点.csv')
            x = mdates.date2num(pd.to_datetime(raw.date))
            xx = np.unique(np.r_[np.linspace(x[0], x[-1], 5000), x])
            assert len(xx) == len(saved)
            return xx, {key: saved[key].to_numpy() for key in series}

        def export(fig, number, *args):
            if number in wanted:
                if source == CURRENT and number in [14, 15]:
                    # build_update.py reserves this margin for its explanatory footer.
                    fig.subplots_adjust(bottom=.16)
                figures[number] = fig
            else:
                module.plt.close(fig)

        module.smooth_daily = smooth
        module.export = export
        nav = READ(source / 'data/period_nav.csv')
        nav.index = pd.to_datetime(nav.pop('date'))
        module.daily_charts(nav)
    return figures


def rich(text=None, size=1000, color='52514E'):
    props = CharacterProperties(latin=DrawingFont(typeface='Noto Sans CJK SC'),
                                ea=DrawingFont(typeface='Noto Sans CJK SC'), sz=size, solidFill=color)
    paragraph = Paragraph(pPr=ParagraphProperties(defRPr=props), endParaRPr=props)
    if text is not None:
        paragraph.r = [RegularTextRun(rPr=props, t=text)]
    return RichText(p=[paragraph])


def chart_for(c, ws, columns, ax, height, show_legend=True):
    chart = ScatterChart()
    chart.scatterStyle = 'line'
    chart.width = 30.48
    chart.height = height
    chart.title = None
    chart.visible_cells_only = False
    chart.display_blanks = 'gap'
    chart.graphical_properties = GraphicalProperties(solidFill='FFFFFF')
    chart.graphical_properties.line.noFill = True
    chart.plot_area.spPr = GraphicalProperties(solidFill='FFFFFF')
    chart.plot_area.spPr.line.noFill = True
    chart.x_axis.axPos = 'b'
    chart.y_axis.axPos = 'l'
    chart.x_axis.scaling.min = ax.get_xlim()[0] + 25569
    chart.x_axis.scaling.max = ax.get_xlim()[1] + 25569
    chart.x_axis.numFmt = 'yy-mm'
    chart.x_axis.majorUnit = 91
    chart.x_axis.tickLblPos = 'low'
    chart.y_axis.tickLblPos = 'low'
    chart.y_axis.scaling.min, chart.y_axis.scaling.max = map(float, ax.get_ylim())
    ticks = ax.get_yticks()
    if len(ticks) > 1:
        chart.y_axis.majorUnit = float(ticks[1] - ticks[0])
    chart.y_axis.title = ax.get_ylabel()
    chart.y_axis.title.tx.rich = rich(ax.get_ylabel())
    chart.y_axis.numFmt = '0.##'
    chart.x_axis.crosses = 'min'
    chart.y_axis.crosses = 'min'
    for axis in [chart.x_axis, chart.y_axis]:
        axis.majorTickMark = 'none'
        axis.minorTickMark = 'none'
        axis.txPr = rich(size=900, color='898781')
        axis.spPr = GraphicalProperties()
        axis.spPr.line.solidFill = 'C3C2B7'
        axis.spPr.line.width = 12700
        grid = GraphicalProperties()
        grid.line.solidFill = 'E1E0D9'
        grid.line.width = 10160
        axis.majorGridlines = ChartLines(spPr=grid)
    if show_legend:
        chart.legend.position = 't'
        chart.legend.overlay = False
        chart.legend.txPr = rich(size=950)
    else:
        chart.legend = None
    n = len(c['export'])
    xref = Reference(ws, min_col=1, min_row=2, max_row=n+1)
    for col in columns:
        key_index = col - 2
        series = Series(Reference(ws, min_col=col, min_row=2, max_row=n+1), xref,
                        title=c['legends'][key_index])
        color = c['colors'][key_index]
        series.graphicalProperties.line.solidFill = color
        series.graphicalProperties.line.width = 20320 if c['no'] in [17, 18] and col == 3 else 25400
        series.marker.symbol = 'none'
        series.smooth = False  # PCHIP is already represented by the dense source vertices.
        for data_source, values in [(series.xVal, c['export'].iloc[:, 0]),
                                    (series.yVal, c['export'].iloc[:, col-1])]:
            data_source.numRef.numCache = NumData(formatCode='General', ptCount=n,
                pt=[NumVal(idx=i, v=float(v)) for i, v in enumerate(values)])
        value = float(c['export'].iloc[-1, col-1])
        is_excess = c['no'] == 15 or (c['no'] in [17, 18] and col == 4)
        label_format = '+0.0"%";-0.0"%";0.0"%"' if is_excess else '0.00'
        series.dLbls = DataLabelList(showVal=False, dLbl=[DataLabel(idx=n-1, dLblPos='r',
            showVal=True, showLegendKey=False, showSerName=False,
            numFmt=label_format, txPr=rich(size=950, color=color))])
        chart.series.append(series)
    return chart


def style_sheet(ws, data=False):
    ws.freeze_panes = 'B2'
    ws.sheet_view.showGridLines = False
    for cell in ws[1]:
        cell.font = Font(name='微软雅黑', bold=True, color='FFFFFF', size=11)
        cell.fill = PatternFill('solid', fgColor='225C91')
        cell.alignment = Alignment(vertical='center', wrap_text=True)
    ws.row_dimensions[1].height = 34
    if data:
        ws.auto_filter.ref = ws.dimensions
        for col in range(1, ws.max_column+1):
            ws.column_dimensions[get_column_letter(col)].width = 32
        for row in ws.iter_rows(min_row=2):
            row[0].number_format = 'yyyy-mm-dd hh:mm:ss.000'
            for cell in row[1:-1]:
                cell.number_format = '0.0000000000'


def main():
    (OUT / '原图参考').mkdir(exist_ok=True)
    sources = []
    for c in CONFIGS:
        meta = json.loads((c['source'] / '图形样式与文字核对.json').read_text())[str(c['no'])]
        c['png'] = c['source'] / meta['png']
        c['svg'] = c['png'].with_suffix('.svg')
        sources += [source_path(c, '平滑展示曲线'), source_path(c, '真实取样节点'), c['png'], c['svg']]
    before = {str(p): SHA(p) for p in sources}
    figures = reconstruct_figures()
    audit = {'status': 'PASS', 'series_source': '原图已经保存的PCHIP平滑展示曲线', 'figures': {}, 'source_sha256': before}
    styles = {}
    for c in CONFIGS:
        no = c['no']
        saved = READ(source_path(c, '平滑展示曲线'))
        raw = READ(source_path(c, '真实取样节点'))
        x = mdates.date2num(pd.to_datetime(raw.date))
        xx = np.unique(np.r_[np.linspace(x[0], x[-1], 5000), x])
        stored_x = mdates.date2num(pd.to_datetime(saved.date))
        assert len(saved) == len(xx) == 5144
        assert np.all(np.diff(xx) > 0)
        assert np.max(np.abs(stored_x - xx)) < 2e-11
        frame = pd.DataFrame({'日期（Excel日期序列，作X轴）': xx+25569})
        for key, field in zip(c['keys'], c['fields']):
            frame[field] = saved[key].to_numpy()
        frame['日期时间（阅读用，不选作Y轴）'] = saved.date.to_numpy()
        c['export'] = frame
        c['csv'] = f"图{no}_{c['name']}_原图全部绘图点.csv"
        frame.to_csv(OUT / c['csv'], index=False, encoding='utf-8-sig', float_format='%.17g')
        pd.testing.assert_frame_equal(READ(OUT / c['csv']), frame, check_exact=True)
        interp_error = max(float(np.max(np.abs(PchipInterpolator(x, raw[key])(xx)-saved[key]))) for key in c['keys'])
        assert interp_error < 1e-10
        fig = figures[no]
        svg = BytesIO()
        fig.savefig(svg, format='svg')
        original_geometry = path_geometries(c['svg'].read_bytes())
        new_geometry = path_geometries(svg.getvalue())
        assert original_geometry and original_geometry == new_geometry, f'Figure {no}: SVG geometry differs'
        shutil.copyfile(c['png'], OUT / '原图参考' / c['png'].name)
        audit['figures'][str(no)] = {'rows': len(frame), 'raw_nodes': len(raw),
            'csv_exact_roundtrip': True, 'svg_curve_and_fill_paths_exactly_match': True,
            'svg_paths_compared': len(original_geometry), 'max_pchip_reconstruction_error': interp_error,
            'first_datetime': saved.date.iloc[0], 'last_datetime': saved.date.iloc[-1],
            'last_values': {field: float(frame[field].iloc[-1]) for field in c['fields']}}
        styles[str(no)] = {'csv': c['csv'], 'x_column': 1,
            'series': [{'column': i+2, 'field': field, 'legend': legend, 'color': '#'+color}
                       for i, (field, legend, color) in enumerate(zip(c['fields'], c['legends'], c['colors']))],
            'panels': [{'ylabel': ax.get_ylabel(), 'xlim_excel': [float(v+25569) for v in ax.get_xlim()],
                        'ylim': list(map(float, ax.get_ylim())), 'yticks': list(map(float, ax.get_yticks()))}
                       for ax in fig.axes], 'original_x_ticks': '每年1、4、7、10月1日，格式yy-mm',
            'original_width_inches': float(fig.get_figwidth()), 'original_height_inches': float(fig.get_figheight())}

    readme = '''四张图的实际绘图数据（截至2026-10-30）

一、这次导出的是什么
每个CSV有5144行，直接取自昨天图片所用的“平滑展示曲线”，包含全部146个真实持有期节点以及原图已有的PCHIP插值点。
它们不是新增的交易日或新的回测观测。本次不重新平滑、不重跑回测。
沪深300、中证1000沿用原版3.27补全结果；Top100为Guardian后仅市值中性化版本。
已用原绘图程序从这些点重建SVG，并逐项核对原图所有曲线及指数超额填色的路径坐标完全一致。

二、CSV放进Excel后怎么画
1. 第一行就是字段名。用“数据→自文本/CSV”导入，编码选择UTF-8，分隔符为逗号。
2. A列是Excel 1900日期系统的日期序列数，保留日内小数；设为日期格式yy-mm即可显示日期。
   最后一列日期时间文本只供阅读，不选作Y轴。不要把A列取整或按行序号等距画线。
3. 插入“散点图→带直线的散点图”，不显示点标记，不勾选Excel再次平滑。
   平滑形状已经由5144个密集采样点给出。
4. 图17/18：上图选A、B、C列（组合毛净值、指数净值）；下图选A、D列（毛累计超额）。
   图14：选A至D列（三条净值线）。图15：选A至C列（两条累计超额线）。
5. 超额列已经是百分点，例如32.0748对应原图的32.0748%，不可再套Excel百分比格式乘以100。
6. 原图的每条系列分别进行PCHIP展示；请直接使用导出的超额列，不要用平滑后的两条净值相减重算，
   否则节点间的曲线会不同。146个真实节点处累计超额仍等于100×（组合净值−基准净值）。

三、附带Excel
“四张图_全部绘图点与Excel图表.xlsx”包含四份数据、四个图表页面（指数图各有上下两个可编辑图表），
并在每页右侧放入昨天原图，方便逐项比对。图例、曲线颜色、数值、坐标范围及末端标注已设置。
CSV本身不保存版式；Excel与Matplotlib的字体和图表渲染不同，可编辑图中的季度刻度采用91天间距，
指数超额图未加面积填色，部分参考线及排版也可能与原图不同。右侧原图及“原图参考”中的PNG与昨天图片完全相同。
若需要图片外观逐像素一致，请直接用这些原图；本次CSV保证其绘图坐标与原图一致。
原图精确坐标范围、色号与列对应关系在“绘图配置.json”及Excel说明页。

四、口径
累计超额是自2021-01-04以来的组合累计收益减基准累计收益，单位为百分点，不是净值比或年度超额简单求和。
毛/净对应零成本/扣费；Top100图例沿用Word“单边15bp”，计算费用仍是0.003×单边换手率。
日期是图中的估值/结算时间及插值坐标，不是每日新的持仓记录。
'''
    (OUT / '00_使用说明.txt').write_text(readme, encoding='utf-8')
    (OUT / '绘图配置.json').write_text(json.dumps(styles, ensure_ascii=False, indent=2), encoding='utf-8')
    wb = Workbook()
    intro = wb.active
    intro.title = '使用说明'
    intro.append(['四张图实际绘图点与Excel图表', '说明'])
    for line in readme.splitlines():
        if line:
            intro.append(['', line])
    intro.append(['字段/图例', '原图颜色及面板'])
    for c in CONFIGS:
        for field, legend, color in zip(c['fields'], c['legends'], c['colors']):
            intro.append([f"图{c['no']}：{field}", f'图例：{legend}；颜色：#{color}'])
    intro.column_dimensions['A'].width = 49
    intro.column_dimensions['B'].width = 125
    for row in intro.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical='top')
        intro.row_dimensions[row[0].row].height = 33
    style_sheet(intro)

    chart_specs = []
    for c in CONFIGS:
        no = c['no']
        ws = wb.create_sheet(f'数据_图{no}')
        ws.append(list(c['export'].columns))
        for row in c['export'].itertuples(index=False, name=None):
            ws.append(row)
        style_sheet(ws, data=True)
        view = wb.create_sheet(f"图{no}_{c['name']}")
        view.append([f"图{no}：{c['name']}（左：可编辑；右：昨天原图）"])
        view['A2'] = '实际曲线点完全一致；Excel字体/刻度/填色等版式差异详见“使用说明”。'
        style_sheet(view)
        view.sheet_view.zoomScale = 75
        view['T2'] = '原图参考（与昨天图片完全相同）'
        image = Image(str(c['png']))
        ratio = 1152 / image.width
        image.width = 1152
        image.height *= ratio
        view.add_image(image, 'T3')
        axes = figures[no].axes
        if no in [17, 18]:
            panels = [(axes[0], [2, 3], 13.1, 'A3', True), (axes[1], [4], 9.8, 'A29', False)]
        else:
            panels = [(axes[0], list(range(2, len(c['keys'])+2)), 13.5128, 'A3', True)]
        for ax, columns, height, anchor, legend in panels:
            chart = chart_for(c, ws, columns, ax, height, legend)
            view.add_chart(chart, anchor)
            chart_specs.append((view.title, ws.title, columns, len(c['export'])))
    workbook = OUT / '四张图_全部绘图点与Excel图表.xlsx'
    wb.save(workbook)

    # Check saved workbook values and chart references/caches independently of CSV writing.
    check = load_workbook(workbook)
    for c in CONFIGS:
        ws = check[f"数据_图{c['no']}"]
        assert ws.max_row == 5145 and ws.max_column == len(c['export'].columns)
        assert [cell.value for cell in ws[1]] == list(c['export'].columns)
        values = np.array([[cell.value for cell in row[1:-1]] for row in ws.iter_rows(min_row=2)], dtype=float)
        np.testing.assert_allclose(values, c['export'].iloc[:, 1:-1].to_numpy(float), rtol=2e-15, atol=1e-12)
        # openpyxl deserializes date-formatted numbers to millisecond datetimes.
        # Verify the underlying numeric X coordinates before that conversion.
        sheet_number = wb.sheetnames.index(ws.title) + 1
        with zipfile.ZipFile(workbook) as z:
            sheet_xml = ET.fromstring(z.read(f'xl/worksheets/sheet{sheet_number}.xml'))
        ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        numeric_x = [float(cell.find('m:v', ns).text)
                     for cell in sheet_xml.findall('.//m:sheetData/m:row/m:c', ns)
                     if cell.get('r', '').startswith('A') and cell.get('r') != 'A1']
        np.testing.assert_allclose(numeric_x, c['export'].iloc[:, 0], rtol=2e-15, atol=1e-12)
    assert sum(len(ws._charts) for ws in check) == 6
    assert sum(len(ws._images) for ws in check) == 4
    for ws in check:
        for chart in ws._charts:
            for series in chart.series:
                assert series.smooth is False
                assert series.xVal.numRef.numCache.ptCount == 5144
                assert series.yVal.numRef.numCache.ptCount == 5144
    assert {str(p): SHA(p) for p in sources} == before
    audit.update(workbook_data_verified=True, workbook_editable_charts=6,
                 workbook_original_reference_images=4, original_sources_unchanged=True)
    (OUT / '校验结果.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    archive = OUT.parent / '四张图_原图绘图数据与Excel_截至20261030.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p, p.relative_to(OUT))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print(json.dumps({'folder': str(OUT), 'workbook': str(workbook), 'zip': str(archive),
                      'csv_files': [c['csv'] for c in CONFIGS], 'rows_each': 5144,
                      'all_original_svg_geometries_match': True, 'status': 'PASS'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
