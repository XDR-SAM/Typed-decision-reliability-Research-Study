"""Windows dashboard for the checkpoint downloads and local research workers."""

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import threading
import time

from local_state import BUNDLE, ROOT, SOURCE, read_json, read_status, run_output
from monitor_metrics import DesktopMetrics, TransferRate


GIB = 1024**3
PERIODS = ('validation', '2024Q4', '2025Q1', '2025Q2', '2025Q3', '2025Q4', '2026Q1', '2026Q2')
WORKERS = {'fetch_weights.py': 'download', 'run_local.ps1': 'worker', 'paper_bundle.py': 'bundle'}
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
WINDOW_TITLE = 'CFPB Research Monitor - Live Details'
MIB = 1024**2


def tail(path, limit=18000):
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size-limit))
            return stream.read(limit).decode('utf-8', errors='replace')
    except OSError:
        return ''


def available_bytes(path):
    # Reading the open file's length shows progress between the worker's log updates.
    try:
        with path.open('rb') as stream:
            return stream.seek(0, os.SEEK_END)
    except OSError:
        return None


def pretty_run(run):
    domain, model, seed = run.split('__')
    return f'{domain.replace("_", " ").title()}  /  {model}  /  Seed {seed}'


def snapshot(root=ROOT):
    catalog = read_json(root/'selected_runs.json')
    download_log = tail(root/'download.log', 64*1024)
    offsets = {}
    for run, offset in re.findall(r'^(?:PROGRESS|DOWNLOADING) (\S+) (\d+)/\d+', download_log, re.M):
        offsets[run] = int(offset)
    transfers = re.findall(r'^DOWNLOADING (\S+) \d+/\d+ bytes from \S+', download_log, re.M)
    worker_log = tail(root/'worker.log', 64*1024)
    phases = re.findall(r'^(?:WAITING FOR VERIFIED WEIGHT|VERIFIED LOCAL|PREDICTING|CALIBRATING|VERIFIED ANALYSIS|COMPARING|VERIFIED PAIRED COMPARISONS) .+$', worker_log, re.M)
    current = phases[-1] if phases else 'Starting local workers'
    checkpoint = read_status(root/'inference_progress.json')
    comparisons = sum(bool(read_status(root/'outputs/neural'/domain/'paired_contrasts.json').get('primary_Laya_minus_matched_frozen_NLL'))
                      for domain in ('debt_collection', 'credit_card'))
    rows = []
    for run, record in sorted(catalog.items()):
        total = record['bytes']
        path = root/'weights'/run/'best.pt'
        complete = available_bytes(path) == total
        partial = path.with_suffix('.pt.part')
        saved = read_status(path.with_suffix('.download.json'))
        live = available_bytes(partial)
        if complete:
            amount = total
        elif live is not None:
            amount = min(total, live)
        elif partial.is_file():
            saved_bytes = saved.get('bytes') if saved.get('sha256') == record['sha256'] else None
            amount = max(0, min(total, saved_bytes if isinstance(saved_bytes, int) else offsets.get(run, 0)))
        else:
            amount = 0
        output = run_output(run, root)
        receipt = read_status(output/'local_receipts.json')
        files = receipt.get('files', {})
        finished = [p for p in PERIODS if f'raw_{p}.csv.gz' in files and (output/f'raw_{p}.csv.gz').is_file()]
        calibrated = bool(read_status(output/'posthoc/complete.json').get('complete'))
        rows.append({'run': run, 'weight': complete, 'bytes': amount, 'total': total, 'periods': finished,
                     'calibrated': calibrated, 'receipts': {p: files[f'raw_{p}.csv.gz'] for p in finished},
                     'device': receipt.get('device'),
                     'source': 'VPS disk' if record['storage'] == 'research_volume' else 'Oracle archive'})
    by_id = {row['run']: row for row in rows}
    transfer = by_id.get(transfers[-1]) if transfers else None
    if transfer and transfer['weight']:
        transfer = None
    active_run = re.search(r'(?:credit_card|debt_collection)__\w+__\d+', current)
    running = by_id.get(active_run[0]) if active_run else None
    if running and running['calibrated']:
        running = next((row for row in rows if not row['calibrated']), None)
    if running:
        pending = next((p for p in PERIODS if p not in running['periods']), None)
        stage = 'Waiting for weight' if not running['weight'] else 'Testing' if pending else 'Calibrating'
        # Old workers announce completed periods. Receipts expose the next pending period.
        current = f'{stage}  ·  {pretty_run(running["run"])}'
        if pending and stage == 'Testing':
            current += f'  ·  {pending}'
            if checkpoint.get('run') == running['run'] and checkpoint.get('period') == pending:
                current += f'  ·  {checkpoint["saved_rows"]:,}/{checkpoint["total_rows"]:,} rows saved'
    finished = bool(read_status(root/'paper-results/COMPLETE.json').get('complete'))
    return {'runs': rows, 'bytes': sum(r['bytes'] for r in rows), 'total': sum(r['total'] for r in rows),
            'weights': sum(r['weight'] for r in rows), 'periods': sum(len(r['periods']) for r in rows),
            'calibrations': sum(r['calibrated'] for r in rows), 'comparisons': comparisons,
            'finished': finished, 'current': current, 'active_run': running['run'] if running else None,
            'transfer': transfer, 'free': shutil.disk_usage(root).free,
            'download_log': download_log, 'worker_log': worker_log}


def run_details(row, data):
    size = f'{row["bytes"]/MIB:,.1f} / {row["total"]/MIB:,.1f} MiB'
    lines = [f'{row["source"]} → This PC', f'Weight: {size}  ·  {"verified" if row["weight"] else "pending"}',
             f'Test results: {len(row["periods"])} / {len(PERIODS)}  ·  Calibration: {"done" if row["calibrated"] else "pending"}']
    if row['device']:
        lines.append(f'Prediction device: {row["device"]}')
    lines.extend(('', 'SAVED TEST PERIODS'))
    for period in PERIODS:
        receipt = row['receipts'].get(period)
        if receipt is None:
            lines.append(f'  {period:<11} Pending')
            continue
        elapsed = receipt.get('seconds')
        rows = receipt.get('rows')
        status = f'{rows:,} rows' if rows is not None else 'Saved'
        if elapsed and rows is not None:
            minutes, seconds = divmod(round(elapsed), 60)
            status += f'  ·  {minutes}m {seconds:02d}s  ·  {rows/elapsed:.1f} rows/s'
        lines.append(f'  {period:<11} {status}')
    run_name = row['run']
    download_events = [event.replace(f' {run_name}', '', 1) for event in data['download_log'].splitlines()
                       if run_name in event and not event.startswith('PROGRESS ')]
    worker_events = [event.replace(f' {run_name}', '', 1) for event in data['worker_log'].splitlines()
                     if run_name in event and event.startswith(('PREDICTING ', 'CALIBRATING ', 'VERIFIED ANALYSIS ', 'WAITING FOR VERIFIED WEIGHT '))]
    if download_events or worker_events:
        lines.extend(('', 'RECENT WORKER LOG'))
        lines.extend(f'  {event}' for event in (download_events[-3:] + worker_events[-3:]))
    return '\n'.join(lines)


def active_workers():
    command = ('@(Get-CimInstance Win32_Process -Filter "Name=\'python.exe\' OR Name=\'powershell.exe\'" '
               '| Select-Object -ExpandProperty CommandLine) | ConvertTo-Json -Compress')
    result = subprocess.run(['powershell.exe', '-NoProfile', '-Command', command],
                            capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW, check=True)
    commands = result.stdout.replace('\\\\', '\\').lower()
    return {log for filename, log in WORKERS.items()
            if str(SOURCE/filename).lower() in commands or str(ROOT/filename).lower() in commands}


def start_workers():
    result = subprocess.run(['powershell.exe', '-NoProfile', '-File', str(SOURCE/'resume_local.ps1')],
                            capture_output=True, text=True, timeout=45, creationflags=NO_WINDOW)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f'Launch exited {result.returncode}')


def read_error(name):
    lines = tail(ROOT/f'{name}.error.log', 3000).splitlines()
    return next((line.strip() for line in reversed(lines) if re.search(r'Error:|Exception:|fatal:', line)), '')


def dashboard(preview=False):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title(WINDOW_TITLE)
    root.geometry(f'{min(1190, root.winfo_screenwidth()-70)}x{min(800, root.winfo_screenheight()-130)}')
    root.minsize(770, 545)
    background, content, foreground, muted, accent = '#111924', '#1a2635', '#f5f7fa', '#b4c3d3', '#51d8b3'
    root.configure(bg=background)
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', font=('Segoe UI', 10), background=background, foreground=foreground)
    style.configure('Monitor.Horizontal.TProgressbar', troughcolor='#344559', background=accent, borderwidth=0, thickness=7)
    style.configure('Treeview', background=content, fieldbackground=content, foreground=foreground, rowheight=27)
    style.configure('Treeview.Heading', background='#28394d', foreground=foreground, font=('Segoe UI', 10, 'bold'))
    style.map('Treeview', background=[('selected', '#386573')], foreground=[('selected', '#ffffff')])
    style.configure('TButton', padding=(12, 7), background='#26374a', foreground=foreground)
    style.map('TButton', background=[('active', '#39536b')])
    style.configure('Monitor.TPanedwindow', background=background)

    body = tk.Frame(root, bg=background, padx=22, pady=18)
    body.pack(fill='both', expand=True)
    title = tk.Frame(body, bg=background)
    title.pack(fill='x')
    tk.Label(title, text='CFPB Research Monitor', font=('Segoe UI', 23, 'bold'), fg=foreground, bg=background).pack(side='left')
    stamp = tk.Label(title, font=('Segoe UI', 9), fg=muted, bg=background)
    stamp.pack(side='right')
    banner = tk.Label(body, font=('Segoe UI', 11), fg=accent, bg=background, anchor='w', justify='left')
    banner.pack(fill='x', pady=(4, 10))

    stages = tk.Frame(body, bg=background)
    stages.pack(fill='x')
    cards = []
    for i, name in enumerate(('1  Download', '2  GPU tests', '3  Calibration', '4  Paper results')):
        stages.grid_columnconfigure(i, weight=1, uniform='stage')
        card = tk.Frame(stages, bg=content, padx=11, pady=9)
        card.grid(row=0, column=i, sticky='nsew', padx=(0 if i == 0 else 5, 0 if i == 3 else 5))
        tk.Label(card, text=name, font=('Segoe UI', 10, 'bold'), fg=muted, bg=content).pack(anchor='w')
        value = tk.Label(card, font=('Segoe UI', 17, 'bold'), fg=foreground, bg=content)
        value.pack(anchor='w', pady=(2, 6))
        bar = ttk.Progressbar(card, maximum=100, style='Monitor.Horizontal.TProgressbar')
        bar.pack(fill='x')
        cards.append((value, bar))

    hardware = tk.Frame(body, bg=content, padx=10, pady=6)
    hardware.pack(fill='x', pady=(9, 0))
    meters = {}
    for column, label in enumerate(('GPU', 'VRAM', 'CPU', 'RAM')):
        hardware.grid_columnconfigure(column, weight=1, uniform='hardware')
        meter = tk.Label(hardware, font=('Segoe UI', 10), fg=foreground, bg=content, anchor='w')
        meter.grid(row=0, column=column, sticky='ew', padx=5)
        meter.configure(text=f'{label}  ·  Reading')
        meters[label] = meter

    transfer_label = tk.Label(body, font=('Segoe UI', 10), fg=accent, bg=background, anchor='w', justify='left')
    transfer_label.pack(fill='x', pady=(8, 0))
    active = tk.Label(body, font=('Segoe UI', 10, 'bold'), fg=foreground, bg=background, anchor='w', justify='left')
    active.pack(fill='x', pady=(3, 7))

    panes = ttk.PanedWindow(body, orient='horizontal', style='Monitor.TPanedwindow')
    panes.pack(fill='both', expand=True)
    table = tk.Frame(panes, bg=background)
    detail = tk.Frame(panes, bg=content, padx=11, pady=8)
    panes.add(table, weight=3)
    panes.add(detail, weight=2)
    columns = ('experiment', 'source', 'download', 'tests', 'calibration')
    tree = ttk.Treeview(table, columns=columns, show='headings', selectmode='browse')
    labels = ('Experiment', 'Weight origin', 'Weight', 'Tests', 'Calibration')
    for column, name, width in zip(columns, labels, (244, 105, 75, 62, 82)):
        tree.heading(column, text=name, anchor='w')
        tree.column(column, width=width, minwidth=52, stretch=column in ('experiment', 'source'), anchor='w')
    tree.tag_configure('complete', foreground=accent)
    tree.tag_configure('working', background='#263f50')
    scroll = ttk.Scrollbar(table, orient='vertical', command=tree.yview)
    scroll.pack(side='right', fill='y')
    tree.configure(yscrollcommand=scroll.set)
    tree.pack(side='left', fill='both', expand=True)
    detail_name = tk.Label(detail, font=('Segoe UI', 10, 'bold'), anchor='w', bg=content, fg=foreground)
    detail_name.pack(fill='x', pady=(0, 4))
    detail_scroll = ttk.Scrollbar(detail, orient='vertical')
    detail_scroll.pack(side='right', fill='y')
    details = tk.Text(detail, width=37, height=8, wrap='word', borderwidth=0, highlightthickness=0,
                      bg=content, fg=muted, font=('Consolas', 10), yscrollcommand=detail_scroll.set, state='disabled')
    details.pack(side='left', fill='both', expand=True)
    detail_scroll.configure(command=details.yview)

    footer = tk.Frame(body, bg=background)
    footer.pack(fill='x', pady=(12, 0))
    action = ttk.Button(footer, text='Open paper results', command=lambda: os.startfile(BUNDLE), state='disabled')
    action.pack(side='left')
    ttk.Button(footer, text='Open logs', command=lambda: os.startfile(ROOT)).pack(side='left', padx=8)
    note = tk.Label(footer, fg=muted, bg=background, anchor='e', font=('Segoe UI', 9))
    note.pack(side='right')

    status = {'workers': None, 'launch_error': '', 'checking': False, 'retried_at': 0.0, 'retries': 0}
    metrics = DesktopMetrics()
    live = {'hardware': {}, 'checking': False}
    rate = TransferRate()
    view = {'data': None, 'selected': None, 'last_text': None}

    def inspect_hardware():
        try:
            live['hardware'] = metrics.sample()
        finally:
            live['checking'] = False

    def update_hardware():
        data = live['hardware']
        gpu = data.get('gpu')
        cpu, ram = data.get('cpu'), data.get('ram')
        if gpu:
            name = gpu['name'].replace('NVIDIA GeForce ', '')
            meters['GPU'].configure(text=f'{name}  ·  {gpu["usage"]}%  ·  {gpu["temperature"]:.0f} °C')
            meters['VRAM'].configure(text=f'VRAM  ·  {gpu["used_mib"]/1024:.2f}/{gpu["total_mib"]/1024:.1f} GiB')
        else:
            meters['GPU'].configure(text='GPU  ·  Reading' if not data else 'GPU  ·  Unavailable')
            meters['VRAM'].configure(text='VRAM  ·  Reading' if not data else 'VRAM  ·  Unavailable')
        meters['CPU'].configure(text=f'CPU  ·  {cpu}%' if cpu is not None else 'CPU  ·  Reading')
        meters['RAM'].configure(text=f'RAM  ·  {ram[0]/GIB:.1f}/{ram[1]/GIB:.1f} GiB' if ram else 'RAM  ·  Reading')
        if not preview and not live['checking']:
            live['checking'] = True
            threading.Thread(target=inspect_hardware, daemon=True).start()

    def show_details(_event=None):
        data = view['data']
        if data is None:
            return
        chosen = tree.selection()
        run = chosen[0] if chosen else data['active_run']
        row = next((r for r in data['runs'] if r['run'] == run), data['runs'][0])
        value = run_details(row, data)
        if value == view['last_text']:
            return
        scroll_position = details.yview()[0] if view['selected'] == row['run'] else 0
        view.update(selected=row['run'], last_text=value)
        detail_name.configure(text=f'{pretty_run(row["run"])}')
        details.configure(state='normal')
        details.delete('1.0', 'end')
        details.insert('1.0', value)
        details.configure(state='disabled')
        details.yview_moveto(scroll_position)

    tree.bind('<<TreeviewSelect>>', show_details)

    def inspect(launch=False):
        try:
            if launch:
                start_workers()
                status['launch_error'] = ''
            status['workers'] = active_workers()
        except Exception as exc:
            status['launch_error'] = str(exc)
        finally:
            status['checking'] = False

    def check_background(launch=False):
        if not status['checking'] and not preview:
            status['checking'] = True
            threading.Thread(target=inspect, args=(launch,), daemon=True).start()

    def refresh():
        try:
            data = snapshot()
        except OSError:
            root.after(2000, refresh)
            return
        count = len(data['runs'])
        view['data'] = data
        speed = rate.update(data['bytes'])
        transfer = data['transfer']
        if transfer:
            rate_text = 'Measuring speed' if speed is None else f'{speed/1024:,.0f} KiB/s'
            mb = f'{transfer["bytes"]/MIB:,.1f}/{transfer["total"]/MIB:,.1f} MiB'
            if transfer['bytes'] == transfer['total']:
                rate_text = 'Verifying checksum'
            target = pretty_run(transfer['run'])
            transfer_label.configure(text=f'Download  ·  {rate_text}  ·  {mb}  ·  {transfer["source"]} → This PC  ·  {target}')
        else:
            transfer_label.configure(text='Download complete  ·  Weights verified on this PC' if data['weights'] == count
                                     else 'Download  ·  Waiting for next weight')
        update_hardware()
        total_periods = count * len(PERIODS)
        stage_progress = [(f'{data["bytes"]/GIB:.1f} / {data["total"]/GIB:.1f} GiB', data['bytes']/data['total']),
                          (f'{data["periods"]} / {total_periods} periods', data['periods']/total_periods),
                          (f'{data["calibrations"]} / {count} runs', data['calibrations']/count),
                          ('Ready' if data['finished'] else f'{data["comparisons"]} / 2 comparisons',
                           (data['comparisons'] + data['finished'])/3)]
        for (label, bar), (value, fraction) in zip(cards, stage_progress):
            label.configure(text=value)
            bar.configure(value=100 * fraction)
        current = data['current']
        contrast = f'Preparing paper results  ·  {data["comparisons"]} / 2 comparisons' if data['calibrations'] == count else current
        active.configure(text='Paper tables and figures are ready.' if data['finished'] else contrast)
        for row in data['runs']:
            key = row['run']
            weight = 'Verified' if row['weight'] else f'{row["bytes"] / row["total"]:.0%}' if row['bytes'] else 'Queued'
            values = (pretty_run(key), row['source'], weight, f'{len(row["periods"])} / {len(PERIODS)}', 'Done' if row['calibrated'] else 'Pending')
            tags = ('complete',) if row['calibrated'] else ('working',) if key == data['active_run'] else ()
            if tree.exists(key):
                tree.item(key, values=values, tags=tags)
            else:
                tree.insert('', 'end', iid=key, values=values, tags=tags)
        if not tree.selection() and data['active_run']:
            tree.selection_set(data['active_run'])
            tree.see(data['active_run'])
        show_details()
        workers = status['workers']
        if data['finished']:
            message = 'Complete  ·  All model results are saved'
            action.configure(state='normal')
        elif status['launch_error']:
            message = f'Launch issue  ·  {status["launch_error"][:130]}'
        elif workers is None:
            message = 'Starting  ·  Checking background workers'
        elif 'download' not in workers and data['weights'] < count:
            message = 'Transfer paused  ·  Saved bytes are available for retry'
            retry_due = time.monotonic()-status['retried_at'] > 60
            if retry_due and status['retries'] < 3 and not status['checking'] and not preview:
                status['retried_at'] = time.monotonic()
                status['retries'] += 1
                check_background(launch=True)
                message = 'Resuming transfer  ·  Using saved bytes'
        elif 'worker' not in workers and data['calibrations'] < count:
            message = 'GPU worker paused  ·  ' + (read_error('worker')[:100] or 'See logs for details')
        elif 'bundle' not in workers:
            message = 'Paper export paused  ·  ' + (read_error('bundle')[:100] or 'See logs for details')
        else:
            message = f'Testing on this PC  ·  {data["weights"]} of {count} weights verified  ·  Weight origin shows the download location'
        banner.configure(text=message)
        note.configure(text=f'{data["free"]/GIB:.1f} GiB free  ·  Closing this window keeps workers running')
        stamp.configure(text='Updated ' + time.strftime('%H:%M:%S'))
        if not preview:
            root.after(2000, refresh)

    def poll_workers():
        check_background()
        root.after(10000, poll_workers)

    refresh()
    if preview:
        root.update()
        print(f'GUI rendered {len(tree.get_children())} runs, {len(cards)} stages and {len(meters)} resource meters')
        assert panes.winfo_width() > 600 and details.winfo_width() > 210 and details.winfo_height() > 100
        root.destroy()
        return
    check_background(launch=True)
    root.after(10000, poll_workers)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', action='store_true')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    if not (ROOT/'selected_runs.json').is_file():
        message = 'Stage the selected checkpoint catalog and reference predictions first. See runner/README.md.'
        if args.snapshot or args.preview:
            raise SystemExit(message)
        ctypes.windll.user32.MessageBoxW(None, message, WINDOW_TITLE, 0x30)
        return
    if args.snapshot:
        print(json.dumps(snapshot(), indent=2))
    elif args.preview:
        dashboard(preview=True)
    else:
        kernel = ctypes.windll.kernel32
        kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        kernel.CreateMutexW.restype = ctypes.c_void_p
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        # The earlier dashboard can remain open while this version starts beside it.
        mutex = kernel.CreateMutexW(None, False, 'Local\\CFPBResearchMonitorLiveDetails')
        already_open = kernel.GetLastError() == 183
        if already_open:
            user = ctypes.windll.user32
            user.FindWindowW.restype = ctypes.c_void_p
            user.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
            user.SetForegroundWindow.argtypes = [ctypes.c_void_p]
            window = user.FindWindowW(None, WINDOW_TITLE)
            if window:
                user.ShowWindow(window, 9)
                user.SetForegroundWindow(window)
        else:
            dashboard()
        if mutex:
            kernel.CloseHandle(mutex)


if __name__ == '__main__':
    main()
