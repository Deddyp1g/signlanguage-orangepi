#!/usr/bin/env bash
# Run only after isolated full-chain acceptance and all candidate jobs finish.
set -euo pipefail
project_dir=/opt/signlanguage-orangepi
candidate_dir="$project_dir/pangu_select_protocol_20261014/isolated_runtime"
api_candidate="$project_dir/pangu_select_protocol_20261014/isolated_api_app"
backup_dir="$project_dir/backups/safe_select_20261012_1300"
test ! -e "$backup_dir"
test "$(sha256sum "$project_dir/signserver/providers.py" | cut -d' ' -f1)" = 97d54737ddf38ef1af792de95bd9c27e590e887451f67ef2d71b084f30924888
test "$(sha256sum "$candidate_dir/pangu_npu_server.py" | cut -d' ' -f1)" = b490d7e4591ffbf2cda24f38b8ee47394b40f3e6e7b23f2aff5b58f41424f01c
test "$(sha256sum "$api_candidate/signserver/providers.py" | cut -d' ' -f1)" = 7c8d5b8b6c6c13712ccdc497a80b7b0e5c4e2019ce644e1b3390739889345b39
test "$(sha256sum "$candidate_dir/select_protocol.py" | cut -d' ' -f1)" = 22d6e6181d6c9d46e7ed7639b672aa15f6e345914ec826697fe752c894535055
test "$(sha256sum "$candidate_dir/select_protocol_constraint.py" | cut -d' ' -f1)" = 21be9354a307c10476dc066fb08bc8d034b230003211a42091565b409efefb33
test "$(sha256sum "$candidate_dir/select_eligibility.py" | cut -d' ' -f1)" = b46a107287dbdc343dc75808e36eb5ebb0fc4c3b146763206b5f28e922fd6646
test ! -e /etc/systemd/system/signversion2-pangu.service.d/50-safe-select.conf
test ! -e /etc/systemd/system/signversion2-api.service.d/50-safe-select.conf
for unit in signversion2-select-isolated-fixed-20261012.service signversion2-select-full-api-v1-20261012.service; do
  test "$(systemctl show "$unit" -p MainPID --value)" = 0
  test "$(systemctl show "$unit" -p ActiveState --value)" = inactive
done
# No second model or API is left running while the production model loads.
if ss -ltn | grep -Eq '127\.0\.0\.1:(8003|5003)[[:space:]]'; then
  echo 'isolated service still listening; deployment not started' >&2
  exit 4
fi
mkdir -p "$backup_dir/signserver" "$backup_dir/systemd"
cp -a "$project_dir/pangu_npu_server.py" "$backup_dir/"
cp -a "$project_dir/signserver/providers.py" "$backup_dir/signserver/"
cp -a /etc/systemd/system/signversion2-pangu.service "$backup_dir/systemd/"
cp -a /etc/systemd/system/signversion2-api.service "$backup_dir/systemd/"
if test -d /etc/systemd/system/signversion2-api.service.d; then
  cp -a /etc/systemd/system/signversion2-api.service.d "$backup_dir/systemd/"
fi
if test -d /etc/systemd/system/signversion2-pangu.service.d; then
  cp -a /etc/systemd/system/signversion2-pangu.service.d "$backup_dir/systemd/"
fi
systemctl show signversion2-pangu.service signversion2-api.service > "$backup_dir/systemd/before-show.txt"
sha256sum "$project_dir/pangu_npu_server.py" "$project_dir/signserver/providers.py" > "$backup_dir/before-sha256.txt"
for f in select_protocol.py select_protocol_constraint.py select_eligibility.py; do
  if test -e "$project_dir/$f"; then cp -a "$project_dir/$f" "$backup_dir/"; fi
done
cp -a "$candidate_dir/pangu_npu_server.py" "$project_dir/pangu_npu_server.py"
for f in select_protocol.py select_protocol_constraint.py select_eligibility.py; do
  cp -a "$candidate_dir/$f" "$project_dir/$f"
done
cp -a "$api_candidate/signserver/providers.py" "$project_dir/signserver/providers.py"
mkdir -p /etc/systemd/system/signversion2-pangu.service.d
mkdir -p /etc/systemd/system/signversion2-api.service.d
install -m 644 "$candidate_dir/50-safe-select-pangu.conf" /etc/systemd/system/signversion2-pangu.service.d/50-safe-select.conf
install -m 644 "$candidate_dir/50-safe-select-api.conf" /etc/systemd/system/signversion2-api.service.d/50-safe-select.conf
systemctl daemon-reload
systemctl start --no-block signversion2-api.service
echo "Production candidate started; require live health and full-chain verification. Backup: $backup_dir"
