# Run the Google Colab CLI from Windows through the colab-cli Docker image.
#   & .\tools\colab\colab.ps1 usage
#   & .\tools\colab\colab.ps1 new -s pilot --gpu T4
# Sign-in state and session metadata live in Docker volumes (colab-cli-config, colab-cli-keyring), never in the repo.
# The project folder is mounted at /work, so local paths such as pilot/run_queue.py work as relative paths.
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$tty = if ([Console]::IsInputRedirected) { '-i' } else { '-it' }
docker run --rm $tty `
    -v colab-cli-config:/root/.config/colab-cli `
    -v colab-cli-keyring:/root/.local/share/python_keyring `
    -v "${root}:/work" `
    colab-cli @args
exit $LASTEXITCODE
