@echo off
setlocal

cd /d "%~dp0"

REM Folder hasil lama. Keduanya ada di .gitignore (outputs_lama_*), jadi
REM harus disalin manual ke folder proyek ini bila mengerjakan di Windows.
set "S16=outputs_lama_vitb16_20261127_210308"
set "B16=outputs_lama_vitb16_20261123_120108"
set "OUT=figures"

echo ==========================================================
echo       GENERATE GAMBAR BAB 4 (4.4 - 4.7, 4.13, 4.14)
echo ==========================================================

REM ---------- 1. Aktifkan environment ----------
echo [1/3] Mengaktifkan environment...
if not exist "dino-env\Scripts\activate.bat" (
    echo Error: virtual environment tidak ditemukan.
    echo Jalankan setup.bat terlebih dahulu.
    exit /b 1
)
call "dino-env\Scripts\activate.bat"
if errorlevel 1 (
    echo Error: gagal mengaktifkan environment.
    exit /b 1
)

REM ---------- 2. Cek data sumber ----------
echo [2/3] Memeriksa data sumber...
if not exist "%S16%\PERBANDINGAN_SESSION.md" (
    echo Error: folder %S16% tidak ditemukan.
    echo Salin folder hasil ViT-S/16 itu ke: %CD%
    exit /b 1
)
if not exist "%B16%\PERBANDINGAN_SESSION.md" (
    echo Error: folder %B16% tidak ditemukan.
    echo Salin folder hasil ViT-B/16 itu ke: %CD%
    exit /b 1
)

REM ---------- 3. Buat gambar ----------
echo [3/3] Membuat gambar ke folder %OUT%\ ...
python generate_figures.py --s16 "%S16%" --b16 "%B16%" --out "%OUT%" --dpi 300
if errorlevel 1 (
    echo Error: pembuatan gambar gagal.
    exit /b 1
)

echo ==========================================================
echo SELESAI. Gambar ada di: %CD%\%OUT%\
echo ==========================================================
endlocal
exit /b 0
