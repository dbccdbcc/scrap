"""Add exactly two statements to the existing Rev 1.4 App.__init__."""
import ast
import copy
from datetime import datetime
from pathlib import Path
import os
import tempfile
import tokenize
import io

BASE = Path(__file__).resolve().parent
BACKUP_ROOT = Path(r'C:\RaceLensHK_Backup') / 'gui_source'


def patch_source(source):
    tree = ast.parse(source, feature_version=(3, 9))
    apps = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'App']
    if len(apps) != 1:
        raise ValueError('Expected one App class.')
    app = apps[0]
    methods = {n.name: n for n in app.body if isinstance(n, ast.FunctionDef)}
    required = {'__init__', 'build_patreon_tab', 'open_patreon_folder', 'launch', 'button', 'emit'}
    if not required.issubset(methods):
        raise ValueError('Expected Rev 1.4 GUI methods missing. No changes made.')
    for name, expected in [('launch', ['self','fn','refresh_dates','label']), ('button',['self','parent','label','cmd']), ('emit',['self','msg'])]:
        args = methods[name].args
        if [x.arg for x in args.args] != expected or args.posonlyargs or args.kwonlyargs:
            raise ValueError('Unexpected GUI method signature: ' + name)
    init = methods['__init__']
    if 'add_backup_tab' in source or 'database_backup_gui' in source:
        raise ValueError('Backup integration already present or conflicting; no changes made.')
    wanted = ast.dump(ast.parse('self.build_patreon_tab(tabs)').body[0], include_attributes=False)
    matches = [(i,n) for i,n in enumerate(init.body) if ast.dump(n, include_attributes=False)==wanted]
    if len(matches) != 1:
        raise ValueError('Expected unique Patreon tab anchor missing; no changes made.')
    index, anchor = matches[0]
    lines = source.splitlines(keepends=True)
    if anchor.lineno != anchor.end_lineno or lines[anchor.lineno-1].strip() != 'self.build_patreon_tab(tabs)':
        raise ValueError('Unexpected anchor layout; no changes made.')
    line = lines[anchor.lineno-1]
    ending = '\r\n' if line.endswith('\r\n') else '\n'
    indent = line[:len(line)-len(line.lstrip())]
    if not line.endswith(('\r','\n')):
        raise ValueError('Unexpected source ending.')
    new = ''.join(lines[:anchor.end_lineno]) + indent + 'from database_backup_gui import add_backup_tab' + ending + indent + 'add_backup_tab(self, tabs)' + ending + ''.join(lines[anchor.end_lineno:])
    actual = ast.parse(new, feature_version=(3,9))
    expected_tree = copy.deepcopy(tree)
    target_app = next(n for n in expected_tree.body if isinstance(n,ast.ClassDef) and n.name=='App')
    target_init = next(n for n in target_app.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    target_init.body[index+1:index+1] = ast.parse('from database_backup_gui import add_backup_tab\nadd_backup_tab(self, tabs)').body
    if ast.dump(actual,include_attributes=False) != ast.dump(expected_tree,include_attributes=False):
        raise ValueError('AST comparison failed; no changes made.')
    return new


def main():
    if os.name != 'nt':
        raise RuntimeError('Install on Windows in the scrap project root.')
    path = BASE / 'race_results_gui.py'
    helper = BASE / 'database_backup_gui.py'
    if not helper.is_file():
        raise RuntimeError('Missing database_backup_gui.py')
    original = path.read_bytes()
    encoding = tokenize.detect_encoding(io.BytesIO(original).readline)[0]
    source = original.decode(encoding)
    new = patch_source(source).encode(encoding)
    ast.parse(helper.read_text(encoding='utf-8'), feature_version=(3,9))
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    backup = BACKUP_ROOT / ('race_results_gui_before_backup_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.py')
    with backup.open('xb') as f:
        f.write(original)
    fd, name = tempfile.mkstemp(prefix='.gui_patch_', suffix='.tmp', dir=BASE)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(new)
        if path.read_bytes() != original:
            raise RuntimeError('GUI changed while preparing patch. No changes made.')
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    print('Installed Database Backup tab. Original GUI saved at:')
    print(backup)
    print('Start launch_gui.bat normally. No database changes performed.')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print('INSTALL FAILED: ' + str(e))
        raise SystemExit(1)
