# Running the DOE in the background (Windows PowerShell)

The Windows equivalent of `nohup python3 run.py &`. The DOE keeps running after you close PowerShell or VS Code.

All commands run from the repository folder:

```powershell
cd <path to the repository>
```

## 1. Set what to run

Edit [config.py](config.py) first: `COMMAND` (`all`, `final`, a single stage, ...), `ALG`, `QUICK`, `WORKERS`.

## 2. Start

```powershell
New-Item -ItemType Directory -Force Project1\results | Out-Null
$p = Start-Process python -ArgumentList "-u", "Project1\code\doe\run.py" -WindowStyle Hidden -RedirectStandardOutput Project1\results\doe.log -RedirectStandardError Project1\results\doe.err -PassThru
$p.Id | Out-File Project1\results\doe.pid
```

| Part | Meaning |
|---|---|
| `python` | the Python 3.13 install that has numpy, scipy and matplotlib |
| `-u` | write output immediately, so the log is always current |
| `-WindowStyle Hidden` | no console window; the run does not depend on this PowerShell session |
| `doe.log` / `doe.err` | progress output / errors (like `nohup.out`) |
| `doe.pid` | process ID, used to check on and stop the run |

## 3. Watch progress

```powershell
Get-Content Project1\results\doe.log -Wait -Tail 20
```

Ctrl+C stops watching, not the run.

## 4. Is it still running?

```powershell
Get-Process -Id (Get-Content Project1\results\doe.pid) -ErrorAction SilentlyContinue
```

A row means it is running; no output means it has finished or stopped. If it stopped early, look at the errors:

```powershell
Get-Content Project1\results\doe.err
```

## 5. Stop

```powershell
taskkill /PID (Get-Content Project1\results\doe.pid) /T /F
```

`/T` stops the main process together with all its worker processes; other Python programs are not affected.

## Resuming

Every finished run is saved as its own JSON file and skipped next time, so after a stop, crash or reboot just start again with step 2. Only runs that were in progress are redone. To start a stage from scratch, delete its folder in `Project1\results\` (e.g. `pilot\`) first.
