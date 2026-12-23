hold () 
{ 
    t=$1;
    wf=$2;
    wt=$3;
    tree=$4;
    until=$5;
    msg=$6;
    .venv/bin/python $S/record.py $t $wf "$msg" "Held patch pending/$t.patch until $until." > /dev/null 2>&1;
    sed -i -E "s/Task $t: complete \(/Task $t: built, held (/; s/Ruling: $t Ruling( \(proposed\))?: /Ruling: $t /; s/Ruling: $t Proposed, replaces the second proposed ruling of round 0: /Ruling: $t /" docs/mvp/exec-state/ledger/progress.md;
    git -C $W/$wt add -A -- . ':!docs/mvp'; git -C $W/$wt add docs/mvp/exec-state/reports;
    git -C $W/$wt commit -qm "local stack: $t (held, not pushed)";
    git -C $W/$wt diff --binary HEAD~1 HEAD > docs/mvp/exec-state/pending/$t.patch;
    git diff --name-only $(git -C $W/$wt rev-parse HEAD~1) $tree -- . ':!docs/mvp' | while read f; do grep -q "^diff --git a/$f b/" docs/mvp/exec-state/pending/$t.patch || echo "LEFT OUT OF THE PATCH: $f"; done;
    cp --update=none $W/$wt/docs/mvp/exec-state/reports/$t-report.md docs/mvp/exec-state/reports/;
    .venv/bin/python $P set $t review --note "built and reviewed clean, tree $tree; held patch until $until" | tail -1
}
