# 数据

行情面板体积约 300 MB，不放进版本库。运行前把下面这些文件拷到本目录。

## 必需的 15 个文件

课程数据集 `dataset/dataset/` 里的 12 个：

```
close_sh.csv       close_sz.csv        收盘价（不复权）
adj_factor_sh.csv  adj_factor_sz.csv   复权因子
vol_sh.csv         vol_sz.csv          成交量（手）
total_mv_sh.csv    total_mv_sz.csv     总市值（万元）
pb_sh.csv          pb_sz.csv           市净率
stk_company_info.csv                  证券名录与一级行业
benchmark.csv                          课程提供的基准
```

课程数据里没有、需要另外补的 3 个：

```
is_st_sh.csv  is_st_sz.csv   ST 标识（0/1），用来剔除 ST/*ST
benchmark_csi300.csv         沪深300 收盘点位，回测的市场基准
```

这三个文件随本仓库的 `数据补丁/` 一起提供；把它拷进本目录即可。

## 格式要求

- 行情文件：第一列是日期（`2020-01-02`），其余列是股票代码，值即为该字段。
- `is_st_*.csv` 同格式，1 表示当期 ST。
- `benchmark_csi300.csv`：第一列日期、一列 `close`。
- 代码会自动做日期去重、沪深两市按列拼接、按 `adj_factor` 复权，缺失值保留不插补。

## 可选

`amount_sh.csv` / `amount_sz.csv`（成交额）用于论文 5.5 节的字段交叉核验；没有这两个文件时脚本会跳过该步，不影响主结果。
