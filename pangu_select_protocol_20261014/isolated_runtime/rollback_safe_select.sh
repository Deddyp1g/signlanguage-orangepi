#!/usr/bin/env bash
set -euo pipefail
project_dir=/opt/signlanguage-orangepi
backup_dir="$project_dir/backups/safe_select_20261012_1300"
test -f "$backup_dir/pangu_npu_server.py"
test -f "$backup_dir/signserver/providers.py"
# Stop the entire model cgroup before restoring files or loading again.
systemctl stop signversion2-api.service signversion2-pangu.service
cp -a "$backup_dir/pangu_npu_server.py" "$project_dir/pangu_npu_server.py"
cp -a "$backup_dir/signserver/providers.py" "$project_dir/signserver/providers.py"
for f in select_protocol.py select_protocol_constraint.py select_eligibility.py; do
  if test -f "$backup_dir/$f"; then
    cp -a "$backup_dir/$f" "$project_dir/$f"
  else
    rm -f -- "$project_dir/$f"
  fi
done
rm -f -- /etc/systemd/system/signversion2-pangu.service.d/50-safe-select.conf
rm -f -- /etc/systemd/system/signversion2-api.service.d/50-safe-select.conf
systemctl daemon-reload
systemctl reset-failed signversion2-pangu.service signversion2-api.service || true
systemctl start --no-block signversion2-api.service
echo 'Previous short_v1 configuration restored; live health verification required.'
