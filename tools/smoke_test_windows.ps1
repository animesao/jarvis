$ErrorActionPreference = 'Stop'

$artifactDirectory = Join-Path $PWD 'release-artifacts'
$installerName = "JARVIS-$env:VERSION-windows-x64-setup.exe"
$installerPath = Join-Path $artifactDirectory $installerName
$checksumPath = "$installerPath.sha256"
$smokeDataRoot = Join-Path $env:TEMP "jarvis-installer-smoke-$([guid]::NewGuid().ToString('N'))"
$smokeDataRootCreated = $false
$localAppDataRoot = $env:LOCALAPPDATA
$installDirectory = if ([string]::IsNullOrWhiteSpace($localAppDataRoot)) {
    $null
} else {
    Join-Path $localAppDataRoot 'Programs\JARVIS'
}
$uninstallKeySuffix = '{2A9C8DA2-57C0-4A1A-9C9A-88427A5DB30A}_is1'
$uninstallKeyPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\$uninstallKeySuffix"
$machineUninstallKeyPath = "HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\$uninstallKeySuffix"
$expectedChecks = @(
    'app.resources',
    'app.version',
    'config.packaged',
    'assets.vosk.ru',
    'assets.vosk.en',
    'assets.piper.ru',
    'assets.piper.en',
    'runtime.portaudio',
    'runtime.native_library',
    'runtime.modules',
    'runtime.onnx_cpu'
)

$installerSize = 'unknown'
$installerHash = 'unknown'
$checksumStatus = 'not-run'
$installStatus = 'not-run'
$assetsStatus = 'not-run'
$selfTestStatus = 'not-run'
$uninstallStatus = 'not-run'
$userDataStatus = 'not-run'
$phase = 'checksum'
$failurePhase = $null
$failureMessage = $null
$failureLine = 0
$installAttempted = $false
$appDataBefore = $env:APPDATA
$appDataRoot = $null
$userConfigPath = $null
$unrelatedPath = $null
$userConfigHashBefore = $null
$unrelatedHashBefore = $null
$reportPath = $null
$installerItem = $null

try {
    if (-not (Test-Path -LiteralPath $installerPath -PathType Leaf) -or
        -not (Test-Path -LiteralPath $checksumPath -PathType Leaf)) {
        throw 'Installer artifact or checksum is missing.'
    }
    $artifactEntries = @(Get-ChildItem -LiteralPath $artifactDirectory -Force)
    $artifactDirectories = @($artifactEntries | Where-Object { $_.PSIsContainer })
    $artifactReparsePoints = @($artifactEntries | Where-Object {
        ($_.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0
    })
    $artifactNames = @($artifactEntries | ForEach-Object { $_.Name })
    if ($artifactEntries.Count -ne 2 -or
        $artifactDirectories.Count -ne 0 -or
        $artifactReparsePoints.Count -ne 0 -or
        $artifactNames -notcontains $installerName -or
        $artifactNames -notcontains "$installerName.sha256") {
        throw 'Downloaded Windows artifact contains an unexpected file set.'
    }
    $installerItem = Get-Item -LiteralPath $installerPath
    $installerSize = [string]$installerItem.Length
    $installerHash = (Get-FileHash -LiteralPath $installerPath -Algorithm SHA256).Hash.ToLowerInvariant()

    $checksumFields = ([System.IO.File]::ReadAllText($checksumPath).Trim() -split '\s+', 2)
    if ($checksumFields.Count -ne 2 -or
        $checksumFields[0].ToLowerInvariant() -ne $installerHash -or
        $checksumFields[1] -ne $installerName) {
        throw 'Installer checksum file does not match the downloaded artifact.'
    }
    $checksumStatus = 'passed'

    $phase = 'install'
    if ([string]::IsNullOrWhiteSpace($installDirectory)) {
        throw 'The clean-runner account has no Local AppData directory.'
    }
    if (Test-Path -LiteralPath $smokeDataRoot) {
        throw 'The unique smoke-test directory already exists.'
    }
    if ((Test-Path -LiteralPath $uninstallKeyPath) -or
        (Test-Path -LiteralPath $machineUninstallKeyPath)) {
        throw 'The clean-runner account or machine already has a J.A.R.V.I.S. install registration.'
    }
    if (Test-Path -LiteralPath $installDirectory) {
        throw 'The per-user default installation directory already exists.'
    }
    New-Item -ItemType Directory -Path $smokeDataRoot | Out-Null
    $smokeDataRootCreated = $true
    $installAttempted = $true
    $setupArguments = @(
        '/VERYSILENT',
        '/SUPPRESSMSGBOXES',
        '/NORESTART',
        '/SP-',
        '/NOICONS'
    )
    $setupProcess = Start-Process -FilePath $installerPath -ArgumentList $setupArguments -PassThru
    if (-not $setupProcess.WaitForExit(120000)) {
        $setupProcess.Kill()
        $setupProcess.WaitForExit()
        throw 'Installer exceeded the two-minute timeout.'
    }
    if ($setupProcess.ExitCode -ne 0) {
        throw 'Installer returned a non-zero exit code.'
    }
    $installStatus = 'passed'

    $phase = 'installed-assets'
    if (-not (Test-Path -LiteralPath (Join-Path $installDirectory 'JARVIS.exe') -PathType Leaf)) {
        throw 'Installed application executable is missing.'
    }
    $uninstaller = Join-Path $installDirectory 'unins000.exe'
    if (-not (Test-Path -LiteralPath $uninstaller -PathType Leaf) -or
        -not (Test-Path -LiteralPath $uninstallKeyPath)) {
        throw 'Installed uninstaller executable or registration is missing.'
    }
    $uninstallRegistration = Get-ItemProperty -LiteralPath $uninstallKeyPath
    if (Test-Path -LiteralPath $machineUninstallKeyPath) {
        throw 'J.A.R.V.I.S. was registered as a machine-wide installation.'
    }
    $registeredUninstallCommand = [string]$uninstallRegistration.UninstallString
    if ([string]::IsNullOrWhiteSpace($registeredUninstallCommand)) {
        throw 'Uninstaller registration is missing its uninstall command.'
    }
    if ($registeredUninstallCommand.StartsWith('"')) {
        $closingQuote = $registeredUninstallCommand.IndexOf('"', 1)
        if ($closingQuote -lt 2) {
            throw 'Uninstaller registration contains a malformed quoted command.'
        }
        $registeredUninstaller = $registeredUninstallCommand.Substring(1, $closingQuote - 1)
    } else {
        $registeredUninstaller = ($registeredUninstallCommand -split '\s+', 2)[0]
    }
    $trimCharacters = [char[]]@('\', '/')
    $registeredUninstallerPath = [System.IO.Path]::GetFullPath($registeredUninstaller).TrimEnd($trimCharacters)
    $expectedUninstallerPath = [System.IO.Path]::GetFullPath($uninstaller).TrimEnd($trimCharacters)
    if (-not $registeredUninstallerPath.Equals(
        $expectedUninstallerPath, [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw 'Uninstaller registration does not point to the installed per-user executable.'
    }
    $registeredInstallLocation = [string]$uninstallRegistration.InstallLocation
    if ([string]::IsNullOrWhiteSpace($registeredInstallLocation)) {
        throw 'Per-user uninstall registration has no install location.'
    }
    $registeredInstallPath = [System.IO.Path]::GetFullPath($registeredInstallLocation).TrimEnd($trimCharacters)
    $expectedInstallPath = [System.IO.Path]::GetFullPath($installDirectory).TrimEnd($trimCharacters)
    if (-not $registeredInstallPath.Equals(
        $expectedInstallPath, [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw 'Registered install location differs from the per-user default directory.'
    }
    $resourceRoot = @(
        (Join-Path $installDirectory '_internal'),
        $installDirectory
    ) | Where-Object {
        (Test-Path -LiteralPath (Join-Path $_ 'config.json') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $_ 'VERSION') -PathType Leaf)
    } | Select-Object -First 1
    if (-not $resourceRoot -or
        (Get-Content -LiteralPath (Join-Path $resourceRoot 'VERSION') -Raw).Trim() -ne $env:VERSION) {
        throw 'Installed packaged configuration or version is missing.'
    }
    $licenseRoot = Join-Path $resourceRoot 'third_party_licenses'
    foreach ($notice in @('PROJECT-LICENSE.txt', 'Vosk-COPYING', 'THIRD_PARTY_NOTICES.md', 'CORRESPONDING-SOURCE.md')) {
        $noticePath = Join-Path $licenseRoot $notice
        if (-not (Test-Path -LiteralPath $noticePath -PathType Leaf) -or (Get-Item -LiteralPath $noticePath).Length -eq 0) {
            throw "Missing or empty installed notice: $noticePath"
        }
    }
    $assetRoot = Join-Path $resourceRoot 'assets'
    foreach ($language in @('ru', 'en')) {
        $voskRoot = Join-Path $assetRoot "vosk-$language"
        $voskModels = @(Get-ChildItem -LiteralPath $voskRoot -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name.StartsWith('vosk-model') -and
                (Test-Path -LiteralPath (Join-Path (Join-Path $_.FullName 'am') 'final.mdl') -PathType Leaf) -and
                (Get-Item -LiteralPath (Join-Path (Join-Path $_.FullName 'am') 'final.mdl')).Length -gt 0 })
        if ($voskModels.Count -eq 0) {
            throw "A required Vosk model is missing."
        }
    }
    foreach ($voiceName in @('ru_RU-denis-medium', 'en_US-joe-medium')) {
        foreach ($suffix in @('.onnx', '.onnx.json', '.MODEL_CARD')) {
            $voiceFile = Join-Path (Join-Path $assetRoot 'piper-voices') "$voiceName$suffix"
            if (-not (Test-Path -LiteralPath $voiceFile -PathType Leaf) -or
                (Get-Item -LiteralPath $voiceFile).Length -le 0) {
                throw 'A required Piper model, metadata, or MODEL_CARD file is missing.'
            }
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $resourceRoot 'portaudio.dll') -PathType Leaf)) {
        throw 'The bundled Windows PortAudio library is missing.'
    }
    $assetsStatus = 'passed'

    $phase = 'self-test'
    $appDataRoot = Join-Path $smokeDataRoot 'AppData'
    $userConfigDirectory = Join-Path $appDataRoot 'JARVIS'
    New-Item -ItemType Directory -Path $userConfigDirectory -Force | Out-Null
    $userConfigPath = Join-Path $userConfigDirectory 'config.json'
    $unrelatedPath = Join-Path $smokeDataRoot 'unrelated-user-data.txt'
    $sentinel = "installer-smoke-$([guid]::NewGuid().ToString('N'))"
    # Deliberately invalid JSON makes any accidental user-config load fail.
    [System.IO.File]::WriteAllText(
        $userConfigPath, "installer-smoke-user-config:$sentinel", [System.Text.Encoding]::ASCII
    )
    [System.IO.File]::WriteAllText($unrelatedPath, $sentinel, [System.Text.Encoding]::ASCII)
    $userConfigHashBefore = (Get-FileHash -LiteralPath $userConfigPath -Algorithm SHA256).Hash
    $unrelatedHashBefore = (Get-FileHash -LiteralPath $unrelatedPath -Algorithm SHA256).Hash
    $reportPath = Join-Path $smokeDataRoot 'self-test.json'
    $env:APPDATA = $appDataRoot
    $appProcess = Start-Process -FilePath (Join-Path $installDirectory 'JARVIS.exe') `
        -ArgumentList @('--self-test-json', "`"$reportPath`"") -PassThru
    if (-not $appProcess.WaitForExit(120000)) {
        $appProcess.Kill()
        $appProcess.WaitForExit()
        throw 'Installed self-test exceeded the two-minute timeout.'
    }
    if ($appProcess.ExitCode -ne 0 -or
        -not (Test-Path -LiteralPath $reportPath -PathType Leaf)) {
        throw 'Installed self-test did not return a successful JSON report.'
    }
    $report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
    if ($report.schema_version -ne 1 -or
        $report.status -isnot [string] -or $report.status -ne 'pass' -or
        $report.version -isnot [string] -or $report.version -ne $env:VERSION -or
        $report.checks -isnot [System.Array] -or
        $report.checks.Count -ne $expectedChecks.Count) {
        throw 'Installed self-test reported a malformed report or unexpected version/check set.'
    }
    foreach ($check in $report.checks) {
        if ($null -eq $check -or $check.id -isnot [string] -or
            $check.required -isnot [bool] -or -not $check.required -or
            $check.status -isnot [string] -or $check.status -ne 'pass' -or
            $check.detail -isnot [string]) {
            throw 'Installed self-test contains a malformed or failed check.'
        }
    }
    foreach ($checkId in $expectedChecks) {
        $matchingChecks = @($report.checks | Where-Object { $_.id -eq $checkId })
        if ($matchingChecks.Count -ne 1 -or $matchingChecks[0].status -ne 'pass') {
            throw 'Installed self-test did not pass every required check.'
        }
    }
    $selfTestStatus = 'passed'
    if ((Get-FileHash -LiteralPath $userConfigPath -Algorithm SHA256).Hash -ne $userConfigHashBefore -or
        (Get-FileHash -LiteralPath $unrelatedPath -Algorithm SHA256).Hash -ne $unrelatedHashBefore) {
        throw 'Self-test changed the user-data preservation fixtures.'
    }
    $userDataStatus = 'passed'
} catch {
    $failurePhase = $phase
    $failureMessage = ([string]$_.Exception.Message -replace '[\r\n]+', ' ')
    if ($null -ne $_.InvocationInfo) {
        $failureLine = $_.InvocationInfo.ScriptLineNumber
    }
} finally {
    if ($appDataRoot) {
        $env:APPDATA = $appDataRoot
    }
    if ($installAttempted) {
        try {
            $uninstaller = Join-Path $installDirectory 'unins000.exe'
            if (Test-Path -LiteralPath $uninstaller -PathType Leaf) {
                $uninstallProcess = Start-Process -FilePath $uninstaller `
                    -ArgumentList @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART') -PassThru
                if (-not $uninstallProcess.WaitForExit(120000)) {
                    $uninstallProcess.Kill()
                    $uninstallProcess.WaitForExit()
                    throw 'Uninstaller exceeded the two-minute timeout.'
                }
                if ($uninstallProcess.ExitCode -ne 0) {
                    throw 'Uninstaller returned a non-zero exit code.'
                }
            } elseif (Test-Path -LiteralPath $installDirectory) {
                throw 'Uninstaller is missing from the installed directory.'
            }
            $remainingEntries = @()
            for ($attempt = 0; $attempt -lt 20; $attempt++) {
                $remainingEntries = @()
                if (Test-Path -LiteralPath $installDirectory -PathType Container) {
                    $remainingEntries = @(Get-ChildItem -LiteralPath $installDirectory -Force -Recurse)
                }
                if ($remainingEntries.Count -eq 0) { break }
                Start-Sleep -Milliseconds 250
            }
            if ($remainingEntries.Count -gt 0) {
                $remainingPaths = @($remainingEntries | Select-Object -First 12 | ForEach-Object {
                    if ($_.PSIsContainer) { "[directory] $($_.FullName)" } else { "[file] $($_.FullName)" }
                })
                $remainingDescription = $remainingPaths -join '; '
                if ($remainingEntries.Count -gt $remainingPaths.Count) {
                    $remainingDescription += "; ... and $($remainingEntries.Count - $remainingPaths.Count) more"
                }
                throw "Installed files remain after uninstallation ($($remainingEntries.Count) entries): $remainingDescription"
            }
            if (Test-Path -LiteralPath $uninstallKeyPath) {
                throw 'Uninstaller registry entry remains after uninstallation.'
            }
            $uninstallStatus = 'passed'
        } catch {
            $uninstallStatus = 'failed'
            if (-not $failurePhase) {
                $failurePhase = 'uninstall'
                $failureMessage = ([string]$_.Exception.Message -replace '[\r\n]+', ' ')
                if ($null -ne $_.InvocationInfo) {
                    $failureLine = $_.InvocationInfo.ScriptLineNumber
                }
            }
        }
    }

    if ($userConfigPath -and $unrelatedPath -and
        (Test-Path -LiteralPath $userConfigPath -PathType Leaf) -and
        (Test-Path -LiteralPath $unrelatedPath -PathType Leaf)) {
        $configPreserved = (Get-FileHash -LiteralPath $userConfigPath -Algorithm SHA256).Hash -eq $userConfigHashBefore
        $unrelatedPreserved = (Get-FileHash -LiteralPath $unrelatedPath -Algorithm SHA256).Hash -eq $unrelatedHashBefore
        if ($configPreserved -and $unrelatedPreserved) {
            $userDataStatus = 'passed'
        } else {
            $userDataStatus = 'failed'
            if (-not $failurePhase) { $failurePhase = 'user-data-preservation' }
        }
    } elseif ($userConfigPath -or $unrelatedPath) {
        $userDataStatus = 'failed'
        if (-not $failurePhase) { $failurePhase = 'user-data-preservation' }
    }

    $env:APPDATA = $appDataBefore
    if ($smokeDataRootCreated -and (Test-Path -LiteralPath $smokeDataRoot)) {
        Remove-Item -LiteralPath $smokeDataRoot -Recurse -Force -ErrorAction SilentlyContinue
    }

    $osLabel = 'Windows x64 (windows-latest)'
    $shaLabel = $installerHash
    $summaryLines = @(
        '## Windows installer smoke test',
        '',
        "- Commit: ``$env:GITHUB_SHA``",
        "- Version: ``$env:VERSION``",
        "- OS: ``$osLabel`` (runner ``$env:RUNNER_OS``)",
        "- Installer: ``$installerName`` ($installerSize bytes)",
        "- SHA-256: ``$shaLabel`` (checksum: ``$checksumStatus``)",
        "- Install: ``$installStatus``",
        "- Installed files and bundled assets: ``$assetsStatus``",
        "- Installed self-test (all required checks): ``$selfTestStatus``",
        "- Uninstall, application-file, and registry removal: ``$uninstallStatus``",
        "- User-data and unrelated-data preservation: ``$userDataStatus``"
    )
    if ($failurePhase) {
        $failureDetail = "Failure phase: $failurePhase; line: $failureLine; detail: $failureMessage"
        $summaryLines += "- Failure details: ``$failureDetail``"
    }
    Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY -Value ($summaryLines -join [Environment]::NewLine) -Encoding utf8
}

if ($failurePhase) {
    $failureDetail = "Failed during $failurePhase at line $failureLine`: $failureMessage; checksum=$checksumStatus install=$installStatus assets=$assetsStatus self-test=$selfTestStatus uninstall=$uninstallStatus user-data=$userDataStatus"
    $escapedFailureDetail = $failureDetail.Replace('%', '%25').Replace("`r", '%0D').Replace("`n", '%0A')
    Write-Output "::error title=Windows installer smoke test::$escapedFailureDetail"
    Write-Error "Windows installer smoke test failed during $failurePhase."
    exit 1
}

$successDetail = "Verified $installerName (version $env:VERSION, SHA-256 $installerHash, checksum passed), per-user installation, bundled Vosk/Piper/PortAudio/neural_runtime resources, installed self-test with all eleven required diagnostic IDs, uninstall and registry removal, and user-data preservation."
$escapedSuccessDetail = $successDetail.Replace('%', '%25').Replace("`r", '%0D').Replace("`n", '%0A')
Write-Output "::notice title=Windows installer smoke test::$escapedSuccessDetail"
