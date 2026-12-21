@echo off
REM ============================================================
REM  Сборка готового .exe для Windows 10 (запустите на Windows)
REM  Требуется: Python 3.9+ и доступ в интернет (для pip).
REM  Результат: dist\VoiceTranslator.exe  (один файл, без консоли)
REM ============================================================

echo [1/2] Установка зависимостей сборки...
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pyinstaller

echo [2/2] Сборка VoiceTranslator.exe ...
pyinstaller --noconfirm --onefile --windowed ^
  --name "VoiceTranslator" ^
  --hidden-import speech_recognition ^
  --hidden-import deep_translator ^
  --hidden-import edge_tts ^
  --hidden-import sounddevice ^
  --hidden-import soundfile ^
  --hidden-import miniaudio ^
  --hidden-import customtkinter ^
  --hidden-import pynput ^
  --hidden-import keyboard ^
  --hidden-import numpy ^
  --collect-all customtkinter ^
  --collect-all sounddevice ^
  --collect-all soundfile ^
  main.py

echo.
echo Готово! Исполняемый файл: dist\VoiceTranslator.exe
echo (настройки сохраняются рядом с exe в config.json)
pause
