from pathlib import Path
root=Path(SPECPATH)
binaries=[(str(root/'tools'/f'{n}.exe'),'tools') for n in ('ffmpeg','ffprobe')]
assert all(Path(p).is_file() for p,_ in binaries), 'Missing bundled FFmpeg tools'
a=Analysis(['app.py'],pathex=[str(root)],binaries=binaries,datas=[],hiddenimports=['PIL.ImageTk'],hookspath=[],runtime_hooks=[],excludes=[],noarchive=False)
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,[],exclude_binaries=True,name='LiftHeightAnalyzer_RC53',console=False)
coll=COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name='LiftHeightAnalyzer_RC53')
