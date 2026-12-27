# BD-24 viva demo: Kafka + Spark Structured Streaming with method C on 50,000 credit-card rows.
#
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1            # start, stream, stop
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 -KeepKafka # leave Kafka running afterwards
#
# Needs: Docker Desktop installed, the Spark image built once
# (docker compose --profile jobs build spark) and the Step 4 pilot replay in BD24_DATA.
# Steps: start Docker Desktop if needed, start Kafka and wait until healthy, run
# scripts/demo_job.py in the Spark container, then stop the containers.
param([switch]$KeepKafka)

# "Continue": Docker writes progress to stderr, which "Stop" would turn into errors in
# Windows PowerShell 5.1; failures are caught from exit codes instead.
$ErrorActionPreference = "Continue"
$started = Get-Date
Set-Location (Split-Path $PSScriptRoot -Parent)

function Step($text) { Write-Host ("[{0,5:N0} s] {1}" -f ((Get-Date) - $started).TotalSeconds, $text) -ForegroundColor Cyan }

Step "1/4 Docker"
docker info --format "{{.ServerVersion}}" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    $deadline = (Get-Date).AddMinutes(3)
    do {
        Start-Sleep 3
        docker info --format "{{.ServerVersion}}" 2>$null | Out-Null
    } until ($LASTEXITCODE -eq 0 -or (Get-Date) -gt $deadline)
    if ($LASTEXITCODE -ne 0) { throw "Docker did not start within 3 minutes" }
}

Step "2/4 Kafka"
docker compose up -d kafka 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) { throw "docker compose up -d kafka failed" }
$deadline = (Get-Date).AddMinutes(2)
do {
    Start-Sleep 2
    $id = docker compose ps -q kafka
    $health = if ($id) { docker inspect -f "{{.State.Health.Status}}" $id } else { "starting" }
} until ($health -eq "healthy" -or (Get-Date) -gt $deadline)
if ($health -ne "healthy") { throw "Kafka is not healthy (status: $health)" }

Step "3/4 Spark job: method C, rows 110,000-159,999 of credit_drift (seed 0) at 2,500 rows/s"
$code = 0
try {
    docker compose run --rm -e PYTHONDONTWRITEBYTECODE=1 spark /opt/spark/bin/spark-submit --master "local[1]" --driver-memory 2g --conf spark.log.level=ERROR /app/scripts/demo_job.py
    $code = $LASTEXITCODE
}
finally {
    if ($KeepKafka) {
        Step "4/4 done (Kafka left running: docker compose down to stop it)"
    } else {
        Step "4/4 stopping containers"
        docker compose --profile jobs down 2>&1 | Out-Null
    }
}
Step ("finished in {0:N0} s, exit code {1}" -f ((Get-Date) - $started).TotalSeconds, $code)
exit $code
