function T = oe_crosscheck(run_dir)
%OE_CROSSCHECK  Independent MATLAB check of the Python OE extension (check E7, run 23).
%
%   oe_crosscheck with no argument (or the Run button) reads the CSV files that
%   simulation/python/export_oe_xcheck.py wrote into
%   simulation/results/run-20261108-23-oe-matlab-xcheck/ and, for every input
%   configuration and every variant (ARX, OE-u, OE-s) at the lag selected in run 21:
%     1. builds the ARX regressor by explicit indexing (no shared code with Python)
%        and solves the one-step least-squares problem by QR (backslash);
%     2. for OE-u / OE-s, runs a Levenberg-Marquardt search of its own, written
%        from the algorithm description in reports/2026-11-08-extension-plan.md
%        (amendment A1): (J'J + lambda*diag(J'J)) step = -J'r via the augmented
%        least-squares system, lambda0 = 1e-3, x10 on rejection, /10 on acceptance,
%        stop at relative cost decrease < 1e-12, lambda > 1e16 or 1000 iterations;
%        OE-s accepts a step only if max|roots(F)| < 1.
%        The simulation is an explicit loop; the Jacobian is the sensitivity
%        recursion psi_k = phi_k(yhat) + sum_j f_j psi_{k-j}, computed with FILTER;
%     3. compares the initial point, final parameters, final cost and the free-run
%        R2 (train / test / total) with the Python values.
%
%   Toolboxes: core MATLAB only. Validated on MATLAB R2025b. Deterministic.
%   Output: run_dir/matlab_oe_xcheck_results.csv and a printed table.

if nargin == 0
    run_dir = fullfile(fileparts(mfilename('fullpath')), '..', 'results', 'run-20261108-23-oe-matlab-xcheck');
end
cfgs = {'siso', 'siso_uk', 'miso', 'miso_uk'};
vars = {'ARX', 'OE-u', 'OE-s'};
rows = {};
for c = 1:numel(cfgs)
    D = readmatrix(fullfile(run_dir, [cfgs{c} '_data.csv']));
    u = D(:, 1:end-1); y = D(:, end);
    for v = 1:numel(vars)
        P = readtable(fullfile(run_dir, sprintf('%s_%s_python.csv', cfgs{c}, vars{v})));
        n = P.lag; uk = P.uk; nt = P.n_train;
        th0_py = table2array(P(1, startsWith(P.Properties.VariableNames, 'theta0_')))';
        th_py = table2array(P(1, startsWith(P.Properties.VariableNames, 'theta_')))';
        [X, t] = regressor(u(1:nt, :), y(1:nt), n, uk);
        th0 = [X, ones(size(X, 1), 1)] \ t;
        if strcmp(vars{v}, 'ARX')
            th = th0; it = 0; status = -1;
        else
            [th, it, status] = lm(u(1:nt, :), y(1:nt), n, uk, th0, strcmp(vars{v}, 'OE-s'));
        end
        ytr = simulate(th, u(1:nt, :), y(1:nt), n, uk);
        cost = 0.5 * sum((y(n+1:nt) - ytr(n+1:end)).^2);
        yfs = simulate(th, u, y, n, uk);
        r2tr = r2(y(1:nt), yfs(1:nt)); r2te = r2(y(nt+1:end), yfs(nt+1:end)); r2to = r2(y, yfs);
        rho = max(abs(roots([1; -th(1:n)])));
        rows(end+1, :) = {cfgs{c}, vars{v}, n, numel(th), it, status, ...
            max(abs(th0 - th0_py)), max(abs(th - th_py)), max(abs(th - th_py)) / max(abs(th_py)), ...
            cost / P.cost_train - 1, r2tr - P.r2_fs_train, r2te - P.r2_fs_test, r2to - P.r2_fs_total, ...
            rho, P.rho, r2te, P.r2_fs_test}; %#ok<AGROW>
    end
end
T = cell2table(rows, 'VariableNames', {'config', 'variant', 'lag', 'p', 'iterations', 'status', ...
    'theta0_maxabs', 'theta_maxabs', 'theta_maxrel', 'cost_rel', 'd_r2_train', 'd_r2_test', ...
    'd_r2_total', 'rho_matlab', 'rho_python', 'r2_test_matlab', 'r2_test_python'});
disp(T);
writetable(T, fullfile(run_dir, 'matlab_oe_xcheck_results.csv'));
fprintf('MATLAB %s\n', version);
end

function [X, t] = regressor(u, y, n, uk)
% Rows k = n+1..N (1-based): [y(k-1..k-n), u1(k-1..k-n), ..., um(k-1..k-n), (u(k,:))].
N = numel(y); m = size(u, 2); rows = (n+1:N)';
X = zeros(numel(rows), n*(1+m) + uk*m);
for j = 1:n
    X(:, j) = y(rows - j);
    for i = 1:m
        X(:, n*i + j) = u(rows - j, i);
    end
end
if uk
    X(:, n*(1+m)+1:end) = u(rows, :);
end
t = y(rows);
end

function yh = simulate(th, u, y, n, uk)
% Free run with yhat(1:n) = y(1:n); explicit loop.
N = size(u, 1); m = size(u, 2);
f = th(1:n); c = th(end);
yh = zeros(N, 1); yh(1:n) = y(1:n);
for k = n+1:N
    v = c + f' * yh(k-1:-1:k-n);
    for i = 1:m
        v = v + th(n*i+1:n*i+n)' * u(k-1:-1:k-n, i);
    end
    if uk
        v = v + th(n*(1+m)+1:n*(1+m)+m)' * u(k, :)';
    end
    yh(k) = v;
end
end

function [th, it, status] = lm(u, y, n, uk, th, stable)
r = y(n+1:end) - sim_tail(th);
cost = 0.5 * (r' * r);
lam = 1e-3; it = 0; status = 0; J = [];
while it < 1000
    it = it + 1;
    if isempty(J)
        yh = simulate(th, u, y, n, uk);
        Phi = regressor(u, yh, n, uk);
        Phi = [Phi, ones(size(Phi, 1), 1)]; %#ok<AGROW>
        J = -filter(1, [1; -th(1:n)], Phi);
        d = max(sum(J.^2, 1)', 1e-12);
    end
    step = [J; diag(sqrt(lam * d))] \ [-r; zeros(numel(d), 1)];
    cand = th + step;
    ok = ~stable || max(abs(roots([1; -cand(1:n)]))) < 1;
    if ok
        rc = y(n+1:end) - sim_tail(cand);
        cc = 0.5 * (rc' * rc);
        ok = isfinite(cc) && cc < cost;
    end
    if ok
        rel = (cost - cc) / cost;
        th = cand; r = rc; cost = cc; J = [];
        lam = max(lam / 10, 1e-20);
        if rel < 1e-12, status = 1; break; end
    else
        lam = lam * 10;
        if lam > 1e16, status = 2; break; end
    end
end
    function e = sim_tail(p)
        s = simulate(p, u, y, n, uk); e = s(n+1:end);
    end
end

function v = r2(y, yh)
v = 1 - sum((y - yh).^2) / sum((y - mean(y)).^2);
end
