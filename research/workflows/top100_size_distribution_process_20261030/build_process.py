"""Self-contained, formula-based reconciliation of size-only Top100 market caps."""
from pathlib import Path
import csv
import hashlib
import json
import zipfile
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from lxml import etree as ET
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.comments import Comment
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter as L
from openpyxl.workbook.properties import CalcProperties

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
SRC = ROOT / 'outputs/top100_guardian_size_only_20261030/data'
READ = lambda p: pd.read_csv(p, float_precision='round_trip')
SHA = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
NAMES = ['00_阅读说明', '01_分档参数', '02_全部持仓过程', '03_最新100只', '04_逐期汇总', '05_分布结果', '06_与原实验核对']
BUCKETS = ['<30亿', '30–50亿', '50–100亿', '100–200亿', '200–500亿', '≥500亿']
LOW = [0, 30, 50, 100, 200, 500]
UP = [30, 50, 100, 200, 500, None]
RAW_HEADERS = ['期序号', '信号日_市值观察日', '买入日', '本期结算日', '股票代码', '行业', '目标权重',
               '总市值_元_原始输入', '流通A市值_元_原始输入', '个股市值质量标记', '本期纳入历史平均_1是0否',
               '总市值_亿元', '流通A市值_亿元', '总市值档位'] + [f'{b}_权重贡献' for b in BUCKETS] + [
               '小于30亿_0或1', '小于50亿_0或1', '小于100亿_0或1', '加权市值贡献_亿元', '原始Score_追溯', '仅市值中性残差_追溯']
PERIOD_HEADERS = ['期序号', '信号日_市值观察日', '纳入历史平均_1是0否', '股票数', '目标权重合计',
                  '市值算术平均_亿元', '市值中位数_亿元', 'P10_亿元', 'P25_亿元', 'P75_亿元', 'P90_亿元',
                  '最小市值_亿元', '最大市值_亿元', '流通A市值中位数_亿元', '低于30亿_权重', '低于50亿_权重', '低于100亿_权重'] + [
                  f'{b}_权重' for b in BUCKETS] + [f'{b}_股票数' for b in BUCKETS] + ['权重加权平均市值_亿元']
CACHE = defaultdict(dict)
VALUES = defaultdict(dict)


def put(ws, row, col, value, formula=None):
    if isinstance(value, np.generic):
        value = value.item()
    cell = ws.cell(row, col, formula if formula is not None else value)
    VALUES[ws.title][cell.coordinate] = value
    if formula is not None:
        CACHE[ws.title][cell.coordinate] = value
    return cell


def ref(sheet, col, row):
    return f"'{sheet}'!{col}{row}"


def rng(sheet, col, first, last):
    return f"'{sheet}'!${col}${first}:${col}${last}"


def styled(ws, widths=None, percent_cols=(), integer_cols=()):
    ws.freeze_panes = 'F2' if ws.title == NAMES[2] else 'B2'
    ws.sheet_view.showGridLines = False
    ws.row_dimensions[1].height = 42
    for c in ws[1]:
        c.font = Font(name='微软雅黑', color='FFFFFF', bold=True, size=10)
        c.fill = PatternFill('solid', fgColor='225C91')
        c.alignment = Alignment(wrap_text=True, vertical='center')
    for col in range(1, ws.max_column+1):
        ws.column_dimensions[L(col)].width = (widths or {}).get(col, 19)
    ws.auto_filter.ref = ws.dimensions
    for col in percent_cols:
        for row in range(2, ws.max_row+1):
            ws.cell(row, col).number_format = '0.00%'
    for col in integer_cols:
        for row in range(2, ws.max_row+1):
            ws.cell(row, col).number_format = '0'


def insert_formula_caches(path, wb):
    """Keep live Excel formulas and store independently computed initial results."""
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    temp = path.with_suffix('.cached.xlsx')
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as dst:
        sheet_map = {f'xl/worksheets/sheet{i+1}.xml': ws.title for i, ws in enumerate(wb)}
        for info in src.infolist():
            data = src.read(info.filename)
            name = sheet_map.get(info.filename)
            if name in CACHE:
                root = ET.fromstring(data)
                found = set()
                for cell in root.findall('.//m:sheetData/m:row/m:c', ns):
                    address = cell.get('r')
                    if address not in CACHE[name]:
                        continue
                    assert cell.find('m:f', ns) is not None
                    value = CACHE[name][address]
                    v = cell.find('m:v', ns)
                    if v is None:
                        v = ET.SubElement(cell, '{'+ns['m']+'}v')
                    if isinstance(value, str):
                        cell.set('t', 'str')
                        v.text = value
                    else:
                        cell.pop('t', None) if hasattr(cell, 'pop') else cell.attrib.pop('t', None)
                        v.text = format(float(value), '.17g')
                    found.add(address)
                assert found == set(CACHE[name])
                data = ET.tostring(root, encoding='utf-8')
            dst.writestr(info, data)
    temp.replace(path)


def save_csv(filename, headers, rows):
    frame = pd.DataFrame(rows, columns=headers)
    frame.to_csv(OUT / filename, index=False, encoding='utf-8-sig', float_format='%.17g')
    return frame


def main():
    inputs = [SRC / s for s in ['target_holdings.csv', 'guardian_then_size_only_target_weights.csv',
                                'period_exposures.csv', 'average_cap_exposures.csv', 'cap_bucket_weights.csv']]
    hashes = {str(p): SHA(p) for p in inputs}
    h = READ(inputs[0]).query("strategy=='size_only'").copy()
    h = h.sort_values(['signal_date', 'total_cap', 'code']).reset_index(drop=True)
    ex = READ(SRC / 'period_exposures.csv').query("strategy=='size_only'").set_index('signal_date')
    avg = READ(SRC / 'average_cap_exposures.csv').query("strategy=='size_only'").iloc[0]
    old_bins = READ(SRC / 'cap_bucket_weights.csv').query("strategy=='size_only'")
    target = READ(SRC / 'guardian_then_size_only_target_weights.csv')
    check_merge = h[['signal_date', 'code', 'weight']].merge(target, on=['signal_date', 'code'], validate='one_to_one')
    assert len(check_merge) == len(h) == 14500
    np.testing.assert_array_equal(check_merge.weight_x, check_merge.weight_y)
    assert h[['signal_date', 'code']].duplicated().sum() == 0
    assert h.groupby('signal_date').size().eq(100).all()
    assert h.total_cap.gt(0).all() and h.weight.eq(.01).all()
    dates = sorted(h.signal_date.unique())
    excluded = ex.index[~ex.cap_quality_ok].tolist()
    assert excluded == ['2026-06-23', '2026-07-21']
    latest = dates[-1]
    wb = Workbook()
    wb.remove(wb.active)
    sheets = {name: wb.create_sheet(name) for name in NAMES}
    wb.calculation = CalcProperties(calcId=191029, fullCalcOnLoad=True, forceFullCalc=True, calcMode='auto')

    params = sheets[NAMES[1]]
    params.append(['市值档位', '下限_亿元_包含', '上限_亿元_不包含', '边界说明'])
    for i, (b, lo, up) in enumerate(zip(BUCKETS, LOW, UP), 2):
        params.append([b, lo, up, '左闭右开；最后一档无上限'])
    styled(params, {1: 20, 4: 42})

    raw = sheets[NAMES[2]]
    raw.append(RAW_HEADERS)
    detail_rows = []
    groups = []
    for period, (day, block) in enumerate(h.groupby('signal_date', sort=True), 1):
        start = len(detail_rows) + 2
        eligible = int(ex.loc[day, 'cap_quality_ok'])
        cap = block.total_cap.to_numpy(float) / 1e8
        weights = block.weight.to_numpy(float)
        bucket_ids = np.searchsorted(np.asarray(LOW), cap, side='right') - 1
        for local, record in enumerate(block.itertuples(index=False)):
            r = len(detail_rows) + 2
            cap_yi = float(cap[local])
            bid = int(bucket_ids[local])
            weight_parts = [float(record.weight) if bid == j else 0.0 for j in range(6)]
            values = [period, day, record.buy_date, record.end_date, record.code, record.industry_name,
                record.weight, record.total_cap, record.float_a_cap, int(record.cap_price_consistent), eligible,
                cap_yi, record.float_a_cap/1e8, BUCKETS[bid], *weight_parts,
                int(cap_yi < 30), int(cap_yi < 50), int(cap_yi < 100), record.weight*cap_yi,
                record.score, record.residual_size_only]
            formulas = {12: f'=H{r}/100000000', 13: f'=I{r}/100000000',
                        21: f'=IF(L{r}<30,1,0)', 22: f'=IF(L{r}<50,1,0)', 23: f'=IF(L{r}<100,1,0)',
                        24: f'=G{r}*L{r}'}
            # Labels and contribution formulas use the same visible boundary table.
            expr = ref(NAMES[1], '$A$', 7)
            for j in reversed(range(5)):
                expr = f'IF(L{r}<{ref(NAMES[1], "$C$", j+2)},{ref(NAMES[1], "$A$", j+2)},{expr})'
            formulas[14] = '='+expr
            for j in range(6):
                low_ref = ref(NAMES[1], '$B$', j+2)
                cond = f'L{r}>={low_ref}'
                if j < 5:
                    cond = f'AND({cond},L{r}<{ref(NAMES[1], "$C$", j+2)})'
                formulas[15+j] = f'=IF({cond},G{r},0)'
            for col, value in enumerate(values, 1):
                put(raw, r, col, value, formulas.get(col))
            detail_rows.append(values)
        groups.append((period, day, start, len(detail_rows)+1, eligible, block.copy(), bucket_ids))
    styled(raw, {5: 16, 6: 17, 8: 24, 9: 24, 11: 25, 14: 20}, [7, *range(15,21)], [1, 10, 11, 21, 22, 23])
    for col in [12, 13, 24]:
        for row in range(2, raw.max_row+1):
            raw.cell(row, col).number_format = '#,##0.000000'
    raw['H1'].comment = Comment('来自原实验 target_holdings.csv 的 total_cap，单位人民币元，观察时点为信号日。非重新抓取的当前市值。', '说明')
    raw['K1'].comment = Comment('由整个原合格股票池截面的市值质量标记决定，不仅检查最终100只股票。0表示保留明细但不计入历史平均。', '说明')
    raw['G1'].comment = Comment('再平衡时目标权重；每只1%。市值档位权重累加此列，不按公司市值占公司市值总和计算。', '说明')

    current = sheets[NAMES[3]]
    current.append(['期内市值升序号'] + RAW_HEADERS[1:])
    latest_rows = detail_rows[-100:]
    for row, source_row in enumerate(range(groups[-1][2], groups[-1][3]+1), 2):
        for col in range(1, len(RAW_HEADERS)+1):
            if col == 1:
                put(current, row, col, row-1, f'=ROW()-1')
            else:
                put(current, row, col, VALUES[NAMES[2]][f'{L(col)}{source_row}'], '='+ref(NAMES[2], L(col), source_row))
    styled(current, {5: 16, 6: 17, 8: 24, 9: 24, 11: 25}, [7, *range(15,21)], [1,10,11,21,22,23])
    current.conditional_formatting.add('L2:L101', ColorScaleRule(start_type='min', start_color='EAF3F8',
        mid_type='percentile', mid_value=50, mid_color='A8D5E2', end_type='max', end_color='2A78D6'))

    period_sheet = sheets[NAMES[4]]
    period_sheet.append(PERIOD_HEADERS)
    period_rows = []
    audit_rows = []
    maps = {'mean_cap_yi': 6, 'median_cap_yi': 7, 'p10_cap_yi': 8, 'p90_cap_yi': 11,
            'median_float_a_cap_yi': 14, 'lt30_weight': 15, 'lt50_weight': 16, 'lt100_weight': 17}
    for period, day, first, last, ok, block, bid in groups:
        r = period+1
        cap = block.total_cap.to_numpy(float)/1e8
        weights = block.weight.to_numpy(float)
        float_cap = block.float_a_cap.to_numpy(float)/1e8
        total_weight = float(weights.sum())
        counts = np.bincount(bid, minlength=6)
        weight_bins = np.bincount(bid, weights=weights, minlength=6)/total_weight
        values = [period, day, ok, len(block), total_weight, float(cap.mean()), float(np.median(cap)),
            float(np.quantile(cap,.1)), float(np.quantile(cap,.25)), float(np.quantile(cap,.75)), float(np.quantile(cap,.9)),
            float(cap.min()), float(cap.max()), float(np.median(float_cap)),
            *[float(weights[cap<t].sum()/total_weight) for t in [30,50,100]],
            *weight_bins.tolist(), *counts.tolist(), float(np.dot(cap,weights)/total_weight)]
        cr = rng(NAMES[2], 'L', first, last)
        wr = rng(NAMES[2], 'G', first, last)
        formulas = {4:f'=COUNTA({rng(NAMES[2], "E", first, last)})', 5:f'=SUM({wr})',
            6:f'=AVERAGE({cr})', 7:f'=MEDIAN({cr})', 8:f'=PERCENTILE({cr},0.1)', 9:f'=PERCENTILE({cr},0.25)',
            10:f'=PERCENTILE({cr},0.75)', 11:f'=PERCENTILE({cr},0.9)', 12:f'=MIN({cr})', 13:f'=MAX({cr})',
            14:f'=MEDIAN({rng(NAMES[2], "M", first, last)})',
            30:f'=SUM({rng(NAMES[2], "X", first, last)})/E{r}'}
        for col, cutoff in [(15,30),(16,50),(17,100)]:
            formulas[col] = f'=SUMIF({cr},"<{cutoff}",{wr})/E{r}'
        for j in range(6):
            formulas[18+j] = f'=SUM({rng(NAMES[2], L(15+j), first, last)})/E{r}'
            formulas[24+j] = f'=COUNTIF({rng(NAMES[2], "N", first, last)},{ref(NAMES[1], "$A$", j+2)})'
        for col, value in enumerate(values, 1):
            put(period_sheet, r, col, value, formulas.get(col))
        period_rows.append(values)
        for key, col in maps.items():
            old_value = float(ex.loc[day,key])
            np.testing.assert_allclose(values[col-1], old_value, rtol=1e-12, atol=1e-10)
            audit_rows.append([day, key, NAMES[4], f'{L(col)}{r}', values[col-1], old_value])
        for j, bucket in enumerate(BUCKETS):
            old = float(old_bins.loc[old_bins.signal_date.eq(day)&old_bins.bucket.eq(bucket),'portfolio_weight'].iloc[0])
            np.testing.assert_allclose(weight_bins[j],old,rtol=0,atol=1e-12)
            audit_rows.append([day,bucket+'_权重',NAMES[4],f'{L(18+j)}{r}',weight_bins[j],old])
    styled(period_sheet, percent_cols=[5,*range(15,24)], integer_cols=[1,3,4,*range(24,30)])
    for row in range(2, 147):
        if VALUES[NAMES[4]][f'C{row}'] == 0:
            for c in period_sheet[row]:
                c.fill = PatternFill('solid', fgColor='FFF2CC')

    summary = sheets[NAMES[5]]
    summary.append(['市值档位', '下限_亿元_包含', '上限_亿元_不包含', '最新一期股票数', '最新一期权重',
                    '历史有效期平均股票数', '历史有效期平均权重', '计算说明'])
    ps = np.array(period_rows, dtype=object)
    valid = ps[:,2].astype(int) == 1
    assert int(valid.sum()) == 143
    quality_range = rng(NAMES[4], 'C', 2, 146)
    distribution = []
    for j, bucket in enumerate(BUCKETS):
        row = j+2
        last_count = int(period_rows[-1][23+j])
        last_weight = float(period_rows[-1][17+j])
        avg_count = float(ps[valid,23+j].astype(float).mean())
        avg_weight = float(ps[valid,17+j].astype(float).mean())
        values = [bucket,LOW[j],UP[j],last_count,last_weight,avg_count,avg_weight,'最新100只等权；历史按143个有效期等权平均']
        formulas = {
            1:'='+ref(NAMES[1],'A',row),2:'='+ref(NAMES[1],'B',row),
            4:f'=COUNTIF({rng(NAMES[3],"N",2,101)},A{row})',
            5:f'=SUM({rng(NAMES[3],L(15+j),2,101)})/SUM({rng(NAMES[3],"G",2,101)})',
            6:f'=AVERAGEIF({quality_range},1,{rng(NAMES[4],L(24+j),2,146)})',
            7:f'=AVERAGEIF({quality_range},1,{rng(NAMES[4],L(18+j),2,146)})'}
        if j < 5:
            formulas[3] = '='+ref(NAMES[1],'C',row)
        for col, value in enumerate(values,1):
            put(summary,row,col,value,formulas.get(col))
        distribution.append(values)
        old_mean = float(old_bins.loc[old_bins.cap_quality_ok&old_bins.bucket.eq(bucket),'portfolio_weight'].mean())
        np.testing.assert_allclose(avg_weight,old_mean,rtol=0,atol=1e-12)
        audit_rows.append(['143期平均',bucket+'_权重',NAMES[5],f'G{row}',avg_weight,old_mean])
    put(summary,8,1,'合计')
    for col in [4,5,6,7]:
        put(summary,8,col,sum(float(row[col-1]) for row in distribution),f'=SUM({L(col)}2:{L(col)}7)')
    summary.append([])
    for col, value in enumerate(['统计指标','最新一期数值','历史有效期平均','单位/口径'],1):
        put(summary,10,col,value)
    summary_metrics = [('市值算术平均',6,'mean_cap_yi'),('市值中位数',7,'median_cap_yi'),('P10',8,'p10_cap_yi'),
        ('P25',9,None),('P75',10,None),('P90',11,'p90_cap_yi'),('最小市值',12,None),('最大市值',13,None),
        ('流通A市值中位数',14,'median_float_a_cap_yi'),('低于30亿元权重',15,'lt30_weight'),
        ('低于50亿元权重',16,'lt50_weight'),('低于100亿元权重',17,'lt100_weight'),
        ('权重加权平均市值',30,None)]
    metric_rows = []
    for row, (label,col,key) in enumerate(summary_metrics,11):
        latest_value = float(period_rows[-1][col-1])
        avg_value = float(ps[valid,col-1].astype(float).mean())
        unit = '权重；历史列为逐期权重的平均' if col in [15,16,17] else '亿元；历史列为逐期该统计量的平均'
        put(summary,row,1,label)
        put(summary,row,2,latest_value,'='+ref(NAMES[4],L(col),146))
        put(summary,row,3,avg_value,f'=AVERAGEIF({quality_range},1,{rng(NAMES[4],L(col),2,146)})')
        put(summary,row,4,unit)
        metric_rows.append([label,latest_value,avg_value,unit])
        if key:
            old = float(avg[key])
            np.testing.assert_allclose(avg_value,old,rtol=1e-12,atol=1e-10)
            audit_rows.append(['143期平均',key,NAMES[5],f'C{row}',avg_value,old])
    put(summary,25,1,'最新信号日/市值观察日');put(summary,25,2,latest,'='+ref(NAMES[3],'B',2))
    put(summary,26,1,'买入日');put(summary,26,2,h.iloc[-1].buy_date,'='+ref(NAMES[3],'C',2))
    put(summary,27,1,'回测结算截止');put(summary,27,2,h.iloc[-1].end_date,'='+ref(NAMES[3],'D',2))
    put(summary,28,1,'全部期数');put(summary,28,2,145,f'=COUNTA({rng(NAMES[4],"B",2,146)})')
    put(summary,29,1,'历史有效期数');put(summary,29,2,143,f'=COUNTIF({quality_range},1)')
    put(summary,30,1,'排除期数');put(summary,30,2,2,f'=COUNTIF({quality_range},0)')
    put(summary,32,1,'中位数手算复核：升序第50与第51只取平均')
    c50 = float(latest_rows[49][11]);c51 = float(latest_rows[50][11])
    put(summary,32,2,(c50+c51)/2,f'=AVERAGE({ref(NAMES[3],"L",51)},{ref(NAMES[3],"L",52)})')
    put(summary,33,1,'历史平均中位数 ≠ 所有持仓记录混在一起求中位数')
    styled(summary,{1:47,2:23,3:25,4:48,5:22,6:27,7:25,8:54})
    summary.auto_filter.ref = 'A1:H7'
    for row in range(2,9):
        summary.cell(row,5).number_format=summary.cell(row,7).number_format='0.00%'
    for row,(label,col,key) in enumerate(summary_metrics,11):
        for out_col in [2,3]:
            summary.cell(row,out_col).number_format='0.00%' if col in [15,16,17] else '#,##0.000000'

    audit_sheet = sheets[NAMES[6]]
    audit_sheet.append(['信号日/汇总口径','指标','过程表复算值','原实验保存值','差值','复核结果'])
    for row,(day,key,sheet,address,value,old) in enumerate(audit_rows,2):
        put(audit_sheet,row,1,day);put(audit_sheet,row,2,key)
        put(audit_sheet,row,3,float(value),f"='{sheet}'!{address}")
        put(audit_sheet,row,4,old)
        put(audit_sheet,row,5,float(value-old),f'=C{row}-D{row}')
        assert abs(value-old) < 1e-8
        put(audit_sheet,row,6,'通过',f'=IF(ABS(E{row})<0.00000001,"通过","需检查")')
    styled(audit_sheet,{1:22,2:34,3:25,4:25,5:25,6:16})
    for row in range(2,audit_sheet.max_row+1):
        audit_sheet.cell(row,5).number_format='0.00E+00'

    instructions = [
        ('版本','Guardian后仅市值中性化 Top100；沿用截至2026-10-30的已交付实验，不是2026-11-29的实时持仓。'),
        ('最快查看','打开05_分布结果：上半部六档分布，下半部均值、中位数、分位数；最新一期与143期平均并列。'),
        ('计算链','02_全部持仓过程 → 03_最新100只 / 04_逐期汇总 → 05_分布结果 → 06_与原实验核对。'),
        ('原始输入','02页G列是目标权重，H/I列是信号日总市值/流通A市值（人民币元）；每个信号日100只、每只1%。'),
        ('公式1：换单位','总市值（亿元）=总市值（元）/100000000。L列保留公式，不提前四舍五入。'),
        ('公式2：逐只分档','按01页边界左闭右开分档：[0,30)、[30,50)、[50,100)、[100,200)、[200,500)、[500,+∞)。'),
        ('公式3：逐只权重贡献','属于某档则贡献该股票的目标权重，否则为0；O:T六列。'),
        ('公式4：档位权重','某档各股票权重贡献之和 / 本期总目标权重。等权100只时，等于该档股票数/100。'),
        ('不是公司市值占比','这里统计组合资金权重/股票数分布，不以“该档公司总市值之和÷全部公司总市值”当作持仓权重。'),
        ('公式5：平均和中位数','均值=AVERAGE(100只市值)；中位数=MEDIAN(100只市值)，排序后即第50与51只的平均。'),
        ('分位数','使用PERCENTILE（等价于PERCENTILE.INC）线性插值，与原实验pandas/numpy分位数口径一致。'),
        ('权重加权均值','SUMPRODUCT(目标权重,市值亿元)/SUM(目标权重)；当前各1%，所以与算术平均相等。'),
        ('历史平均','先每期单独计算，再对143个有效截面等权平均；不按天数或收益加权。平均中位数不是混合所有记录求中位数。'),
        ('异常日期','2026-06-23、2026-07-21存在原市值字段一致性问题。全部145期明细保留；K列/逐期C列标记0，历史平均排除。'),
        ('质量标记区别','J列是该持仓个股标记；K列是整个合格股票池截面标记，历史平均依据K列。'),
        ('最新日期','最新信号日/市值观察日2026-10-20；2026-10-21买入；本期结算2026-10-30。市值并非10月30日重新抓取。'),
        ('中性化范围','Score在固定Guardian通过池内对截距和ln总市值做OLS，残差选100只；本表接续已选持仓做分布统计，不重跑选股。'),
        ('如何复算','点击计算单元格即可看到公式。修改02页原始市值或权重后，Excel自动重算；Ctrl+Alt+F9可强制全工作簿重算。'),
        ('读取说明','所有公式保留，并写入从原始持仓独立计算的初始结果缓存；不依赖外部工作簿、宏或联网。'),
        ('固定表格范围','本工作簿对应固定145期×100只。若增删行、重新排序02页或改成其他持仓数，需同步调整逐期引用范围。'),
        ('最新表排序','03页按导出时市值升序排列，第32行手算中位数复核基于此排序。改动市值后以MEDIAN公式结果为准。'),
        ('参数修改','若更改档位阈值，保持边界连续升序并同步档位名称；低于30/50/100亿元指标为独立固定阈值，不随档位参数改变。'),
        ('颜色','深蓝为表头；原始输入列字体蓝色，公式列字体绿色；逐期汇总黄色两行为历史平均排除项。'),
        ('CSV','附带最新100只、全部14500条、逐期145条、六档分布、统计指标CSV；CSV保存计算结果，Excel保存公式。'),
    ]
    intro = sheets[NAMES[0]]
    intro.append(['项目','说明'])
    for row in instructions:
        intro.append(row)
    styled(intro,{1:30,2:125})
    for row in range(2,intro.max_row+1):
        intro.cell(row,2).alignment=Alignment(wrap_text=True,vertical='top')
        intro.row_dimensions[row].height=35
    input_font=Font(name='微软雅黑',color='1F4E78',size=10)
    formula_font=Font(name='微软雅黑',color='26734D',size=10)
    for row in raw.iter_rows(min_row=2):
        for cell in row:
            cell.font=formula_font if cell.data_type=='f' else input_font
    wb.active = wb.sheetnames.index(NAMES[5])
    path = OUT / 'Top100仅市值中性化_市值分布计算过程表.xlsx'
    wb.save(path)
    insert_formula_caches(path,wb)

    save_csv('01_最新100只_市值分布计算明细.csv',['期内市值升序号']+RAW_HEADERS[1:],[[i+1,*row[1:]] for i,row in enumerate(latest_rows)])
    save_csv('02_全部145期_14500条持仓计算明细.csv',RAW_HEADERS,detail_rows)
    save_csv('03_逐期市值统计与分布.csv',PERIOD_HEADERS,period_rows)
    save_csv('04_最终市值分布_最新与历史平均.csv',list(next(summary.iter_rows(min_row=1,max_row=1,values_only=True))),distribution)
    save_csv('05_均值中位数与分位数.csv',['统计指标','最新一期数值','历史有效期平均','单位_口径'],metric_rows)
    (OUT/'00_阅读说明.txt').write_text('\n\n'.join(f'{a}：{b}' for a,b in instructions)+'\n',encoding='utf-8')

    # Validate the persisted workbook, including every formula cache and dependency reference.
    actual=load_workbook(path,data_only=True,read_only=True)
    formulas=load_workbook(path,data_only=False,read_only=True)
    total_formulas=0
    for name,expected_cells in CACHE.items():
        found=0
        for rownum,(data_row,formula_row) in enumerate(zip(actual[name].iter_rows(),formulas[name].iter_rows()),1):
            for colnum,(cell,fcell) in enumerate(zip(data_row,formula_row),1):
                address=f'{L(colnum)}{rownum}'
                if address not in expected_cells:
                    continue
                value=expected_cells[address]
                assert fcell.data_type=='f' and fcell.value.startswith('=')
                assert '[' not in fcell.value, 'No external references permitted'
                if isinstance(value,str):
                    assert cell.value==value,(name,address,cell.value,value)
                else:
                    np.testing.assert_allclose(cell.value,value,rtol=1e-13,atol=1e-10)
                found+=1
        assert found==len(expected_cells)
        total_formulas+=found
    # Independently regroup persisted stock caps using pandas cut, rather than bucket searchsorted.
    persisted=list(actual[NAMES[2]].values)
    stock=pd.DataFrame(persisted[1:],columns=persisted[0])
    cats=pd.cut(stock['总市值_亿元'],[0,30,50,100,200,500,np.inf],labels=BUCKETS,right=False)
    assert cats.astype(str).tolist()==stock['总市值档位'].tolist()
    independently=stock.assign(bucket=cats).groupby(['信号日_市值观察日','bucket'],observed=False)['目标权重'].sum()
    base=old_bins.set_index(['signal_date','bucket']).portfolio_weight.reindex(independently.index)
    np.testing.assert_allclose(independently.to_numpy(),base.to_numpy(),rtol=0,atol=1e-12)
    assert actual[NAMES[5]]['D8'].value==100
    assert abs(actual[NAMES[5]]['E8'].value-1)<1e-12
    assert abs(actual[NAMES[5]]['G8'].value-1)<1e-12
    assert abs(actual[NAMES[5]]['B12'].value-actual[NAMES[5]]['B32'].value)<1e-10
    actual.close();formulas.close()
    assert {str(p):SHA(p) for p in inputs}==hashes
    audit={'status':'PASS','strategy':'size_only','latest_signal':latest,'cutoff':h.end_date.max(),
        'holdings_rows':14500,'periods':145,'valid_periods':143,'excluded_signal_dates':excluded,
        'formula_cells_verified':total_formulas,'prior_experiment_metric_comparisons':len(audit_rows),
        'latest_mean_cap_yi':period_rows[-1][5],'latest_median_cap_yi':period_rows[-1][6],
        'latest_bucket_weights':dict(zip(BUCKETS,period_rows[-1][17:23])),
        'historical_mean_period_mean_cap_yi':float(ps[valid,5].astype(float).mean()),
        'historical_mean_period_median_cap_yi':float(ps[valid,6].astype(float).mean()),
        'all_formula_caches_verified':True,'persisted_stock_distribution_independently_regrouped':True,
        'original_inputs_unchanged':True,'source_sha256':hashes,
        'calculation_verification':'Python独立复算与既有实验逐项核对；保存Excel公式及结果缓存，未调用Excel或LibreOffice计算引擎。'}
    (OUT/'校验结果.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=OUT.parent/'Top100仅市值中性化_市值分布计算过程表_截至20261030.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p,p.relative_to(OUT))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print(json.dumps({k:v for k,v in audit.items() if k!='source_sha256'},ensure_ascii=False,indent=2))
    print(path)
    print(archive)


if __name__=='__main__':
    main()
