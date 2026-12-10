"""RaceLens HK local database backup; no model or database writes."""
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile
from datetime import datetime
from tkinter import ttk, messagebox

BACKUP_ROOT = Path(r'C:\RaceLensHK_Backup')
DUMP_EXE = Path(r'C:\Program Files\MySQL\MySQL Server 8.0\bin\mysqldump.exe')
BASE = Path(__file__).resolve().parent
NAME = re.compile(r'hkjc_\d{4}-\d{2}-\d{2}_\d{6}(?:_\d{6})?\.sql\Z')


def configuration():
    from dotenv import dotenv_values
    values = dotenv_values(BASE / '.env')
    for key in ('DB_HOST', 'DB_USER', 'DB_PASSWORD', 'DB_NAME', 'DB_PORT'):
        if key in os.environ and os.environ[key] != (values.get(key) or ('3306' if key == 'DB_PORT' else '')):
            raise RuntimeError('Conflicting environment setting: ' + key)
    if values.get('DB_HOST') not in ('localhost', '127.0.0.1', '::1'):
        raise RuntimeError('Backup is restricted to a local MySQL server.')
    if values.get('DB_NAME') != 'hkjc' or (values.get('DB_PORT') or '3306') != '3306':
        raise RuntimeError('Expected local hkjc on port 3306; check .env.')
    if not values.get('DB_USER') or not values.get('DB_PASSWORD'):
        raise RuntimeError('DB_USER or DB_PASSWORD is missing in .env.')
    return values


def option_value(value):
    if any(c in value for c in '\r\n\x00'):
        raise ValueError('Unsupported newline or NUL in MySQL credential.')
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest().upper()


def check_dump(path):
    if path.stat().st_size == 0:
        raise RuntimeError('Empty SQL dump.')
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size - 8192))
        tail = f.read()
    if not re.search(rb'(?m)^-- Dump completed on [^\r\n]+\r?\n?\s*\Z', tail):
        raise RuntimeError('SQL dump completion marker missing.')


def create_backup(log, root=BACKUP_ROOT, exe=DUMP_EXE, config=None):
    if os.name != 'nt' and config is None:
        raise RuntimeError('This backup is configured for Windows only.')
    cfg = configuration() if config is None else config
    if not exe.is_file():
        raise RuntimeError('mysqldump.exe not found at configured path.')
    root.mkdir(parents=True, exist_ok=True)
    # Unique filename; never replace a prior completed backup.
    filename = 'hkjc_' + datetime.now().strftime('%Y-%m-%d_%H%M%S_%f') + '.sql'
    target = root / filename
    sidecar = root / (filename + '.sha256.csv')
    # Temporary credential file in current user's temp directory, not backup/Git.
    # mysqldump reads the option file; password never passed on command line.
    log('Starting full local hkjc SQL backup. Stop any external DB writers/DDL.')
    with tempfile.TemporaryDirectory(prefix='racelens_mysql_') as authdir, tempfile.TemporaryDirectory(prefix='.backup_stage_', dir=root) as stage:
        opt = Path(authdir) / 'client.cnf'
        opt.write_text('[client]\npassword=' + option_value(cfg['DB_PASSWORD']) + '\n', encoding='utf-8')
        try:
            os.chmod(opt, 0o600)
            partial = Path(stage) / filename
            env = dict(os.environ)
            env.pop('MYSQL_PWD', None)
            # Ignore user's login-path file for this invocation (MySQL test-login override).
            env['MYSQL_TEST_LOGIN_FILE'] = str(Path(authdir) / 'nonexistent.mylogin.cnf')
            args = [str(exe), '--defaults-file=' + str(opt), '--host=' + cfg['DB_HOST'],
                    '--port=3306', '--protocol=TCP', '--user=' + cfg['DB_USER'],
                    '--single-transaction', '--quick', '--routines', '--triggers', '--events',
                    '--no-tablespaces', '--set-gtid-purged=OFF', '--default-character-set=utf8mb4',
                    '--comments', '--dump-date', '--result-file=' + str(partial), 'hkjc']
            result = subprocess.run(args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), timeout=1800)
        finally:
            opt.unlink(missing_ok=True)
        if result.returncode != 0:
            # Do not expose raw client error strings or secrets in shared GUI log.
            raise RuntimeError('mysqldump failed (exit code %s); no completed backup published. Check credentials and local MySQL.' % result.returncode)
        if result.stderr.strip():
            # Fail closed on any warning; do not silently publish potentially incomplete data.
            raise RuntimeError('mysqldump emitted a warning/error; backup not published. Run manual dump for diagnosis.')
        check_dump(partial)
        sha = digest(partial)
        manifest = Path(stage) / sidecar.name
        with manifest.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Algorithm', 'Hash', 'Path'])
            writer.writerow(['SHA256', sha, str(target)])
        if target.exists() or sidecar.exists():
            raise RuntimeError('Backup filename collision; no overwrite.')
        # Same filesystem; no overwrite on Windows. Manifest published last.
        partial.rename(target)
        try:
            manifest.rename(sidecar)
        except Exception:
            target.unlink(missing_ok=True)
            raise
    log('SQL dump created: ' + str(target))
    log('Size: %s bytes' % target.stat().st_size)
    log('SHA256: ' + sha)
    verify_backup(target, log)
    return target


def verify_backup(path, log):
    manifest = path.with_name(path.name + '.sha256.csv')
    if not manifest.is_file():
        raise RuntimeError('Original checksum sidecar missing; cannot verify this backup.')
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1 or rows[0].get('Algorithm', '').upper() != 'SHA256':
        raise RuntimeError('Invalid checksum sidecar.')
    expected = rows[0].get('Hash', '').upper()
    if not re.fullmatch(r'[0-9A-F]{64}', expected):
        raise RuntimeError('Invalid SHA-256 value.')
    # PowerShell may store an absolute Windows path; compare only the filename.
    saved_name = rows[0].get('Path', '').replace('\\', '/').rsplit('/', 1)[-1]
    if saved_name != path.name:
        raise RuntimeError('Checksum sidecar references another file.')
    check_dump(path)
    if digest(path) != expected:
        raise RuntimeError('SHA-256 mismatch: ' + path.name)
    log('PASS: SQL completion marker and stored SHA-256 match: ' + path.name)
    log('Restore verification NOT performed; copy to independent storage separately.')


def latest_backup(root=BACKUP_ROOT):
    candidates = [p for p in root.glob('hkjc_*.sql') if p.is_file() and NAME.fullmatch(p.name)]
    if not candidates:
        raise RuntimeError('No SQL backup found.')
    return max(candidates, key=lambda p: p.name)


def add_backup_tab(app, tabs):
    frame = ttk.Frame(tabs, padding=12)
    tabs.add(frame, text='Database Backup')
    ttk.Label(frame, text='Local database backup', font=('Segoe UI', 16, 'bold')).pack(anchor='w')
    ttk.Label(frame, text='hkjc | Full SQL dump | Timestamped versions | SHA-256').pack(anchor='w', pady=(4, 4))
    ttk.Label(frame, text=str(BACKUP_ROOT)).pack(anchor='w', pady=(0, 6))
    buttons = ttk.Frame(frame)
    buttons.pack(anchor='w', pady=4)
    def run_backup():
        if app.busy:
            return
        app.launch(lambda: create_backup(app.emit), refresh_dates=False, label='Database backup')
    def verify_latest():
        if app.busy:
            return
        app.launch(lambda: verify_backup(latest_backup(), app.emit), refresh_dates=False, label='Verify SQL backup')
    def open_folder():
        if app.busy:
            return
        try:
            BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
            os.startfile(str(BACKUP_ROOT))
        except Exception:
            messagebox.showerror('Database backup', 'Could not open backup folder.')
    app.button(buttons, 'Create Full Backup', run_backup)
    app.button(buttons, 'Verify Latest Backup', verify_latest)
    app.button(buttons, 'Open Backup Folder', open_folder)
    ttk.Label(frame, text='Use monthly or before upgrades. No automatic deletion.\nStop external database jobs before backup.\nFile verification is not a restore test. Copy backups to separate storage.', justify='left').pack(anchor='w', pady=8)
