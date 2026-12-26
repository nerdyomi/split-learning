# Allow other laptops on the network to reach the split learning server.
# Run ONCE on the SERVER laptop in an Administrator PowerShell:
#     powershell -ExecutionPolicy Bypass -File scripts\open_firewall.ps1
# Remove later with:
#     Remove-NetFirewallRule -DisplayName "Split Learning (CSE711)"
param([int[]]$Ports = @(5000, 8000))

New-NetFirewallRule -DisplayName "Split Learning (CSE711)" -Direction Inbound -Protocol TCP `
    -LocalPort $Ports -Action Allow -Profile Any | Out-Null
Write-Host "Inbound TCP ports $($Ports -join ', ') are now open."
Write-Host "This machine's IPv4 addresses:"
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
    ForEach-Object { Write-Host "   $($_.IPAddress)   ($($_.InterfaceAlias))" }
