@echo off
REM ============================================================================
REM  OBWX 「仅训练类（void class）」三方案 —— GPU 批量对照脚本
REM
REM  数据集事实：train 6650 类 / 118,359 张；val / test 各 3447 类。
REM  其中 3,203 个类（48.2%）在验证/测试里一张样本都没有，却占了 48,045 张训练图。
REM  本脚本的四个对照组全部保留这 6650 类与全部训练图，不删类、不丢数据。
REM
REM  用法：在项目根目录 F:\OBWX 下执行
REM      training\run_schemes.bat
REM  结果写入 output\void_class_results\results\，绝不覆盖 output\results。
REM ============================================================================
setlocal

set PY=python
set EPOCHS=%1
if "%EPOCHS%"=="" set EPOCHS=80

echo ============================================================
echo  void-class 三方案对照实验  epochs=%EPOCHS%
echo ============================================================

REM ---------- 方案 0：基线（应与 10.7 的 MaxViT+ConvNeXt 75.21 接近） ----------
%PY% -m training.run_v2 --scheme 0 --model fusion    --epochs %EPOCHS% --tag s0_base
%PY% -m training.run_v2 --scheme 0 --model maxvit_t  --epochs %EPOCHS% --tag s0_base_single

REM ---------- 方案 1：双分类头（训练 6650 类，推理期屏蔽 3203 类） ----------
%PY% -m training.run_v2 --scheme 1 --model fusion    --epochs %EPOCHS% --tag s1_mask
%PY% -m training.run_v2 --scheme 1 --model maxvit_t  --epochs %EPOCHS% --tag s1_mask_single

REM ---------- 方案 2：方案 1 + 训练期类权（仅训练类 loss 权重 0.3） ----------
%PY% -m training.run_v2 --scheme 2 --model fusion    --epochs %EPOCHS% --void-weight 0.3 --tag s2_w03
%PY% -m training.run_v2 --scheme 2 --model fusion    --epochs %EPOCHS% --void-weight 0.1 --tag s2_w01

REM ---------- 方案 3：SupCon 负样本（分类头缩到 3447 类） ----------
REM batch_size 会自动减半（一个 batch 内含两个视图），显存不足时再手动下调。
%PY% -m training.run_v2 --scheme 3 --model fusion --epochs %EPOCHS% --supcon-weight 0.1 --tag s3_sc01
%PY% -m training.run_v2 --scheme 3 --model fusion --epochs %EPOCHS% --supcon-weight 0.5 --tag s3_sc05

echo.
echo ============================================================
echo  全部完成。结果在 output\void_class_results\results\
echo ============================================================
endlocal
