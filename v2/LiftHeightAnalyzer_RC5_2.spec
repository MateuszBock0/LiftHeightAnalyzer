# Windows portable build; frozen measurement modules are collected as source.
from pathlib import Path
root = Path(SPECPATH)
a = Analysis([str(root / 'LiftHeightAnalyzer_RC5_2.py')], pathex=[str(root)],
    binaries=[], datas=[], hiddenimports=['LiftHeightAnalyzer','LiftHeightAnalyzer_v2'],
    hookspath=[], hooksconfig={}, runtime_hooks=[], excludes=[],
    noarchive=False, module_collection_mode={'LiftHeightAnalyzer':'py','LiftHeightAnalyzer_v2':'py'})
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='LiftHeightAnalyzer',
    debug=False, strip=False, upx=False, console=True)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='LiftHeightAnalyzer')
