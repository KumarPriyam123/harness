# Run the Google Colab CLI from Windows through the colab-cli Docker image.
#   & .\tools\colab\colab.ps1 usage
#   & .\tools\colab\colab.ps1 new -s pilot --gpu T4
#   'print(1)' | & .\tools\colab\colab.ps1 exec -s pilot      (piped code is forwarded to the container)
# Sign-in state and session metadata live in Docker volumes (colab-cli-config, colab-cli-keyring), never in the repo.
# The project folder is mounted at /work, so local paths such as pilot/run_queue.py work as relative paths.
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$vols = @('-v', 'colab-cli-config:/root/.config/colab-cli',
          '-v', 'colab-cli-keyring:/root/.local/share/python_keyring',
          '-v', "${root}:/work")
if ($MyInvocation.ExpectingInput) {
    # Windows PowerShell 5.1 prepends a byte-order mark when piping to a native program, which breaks the remote
    # Python parser. Write piped code to a BOM-free file in the mounted folder and pass it with -f instead.
    $tmp = Join-Path $PSScriptRoot '.tmp'
    New-Item -ItemType Directory -Force $tmp | Out-Null
    $name = 'exec_' + [guid]::NewGuid().ToString('N').Substring(0, 8) + '.py'
    [IO.File]::WriteAllText((Join-Path $tmp $name), (($input | Out-String)), (New-Object System.Text.UTF8Encoding $false))
    docker run --rm -i @vols colab-cli @args -f "/work/tools/colab/.tmp/$name"
    $rc = $LASTEXITCODE
    Remove-Item (Join-Path $tmp $name)
    exit $rc
} elseif ([Console]::IsInputRedirected) {
    docker run --rm -i @vols colab-cli @args
} else {
    docker run --rm -it @vols colab-cli @args
}
exit $LASTEXITCODE
