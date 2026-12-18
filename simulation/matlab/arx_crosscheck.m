function traj = arx_crosscheck(run_dir)
%ARX_CROSSCHECK  Independent MATLAB check of the Python ARX results (run 08).
%
%   arx_crosscheck with no argument (or the Run button in the MATLAB editor)
%   checks both source runs of run 08, located relative to this file:
%   run-20261022-01-arx-narx-paper (PW) and run-20261022-02-arx-narx-authorsequiv (AE).
%   traj = arx_crosscheck(...) also returns the data and the MATLAB and Python
%   trajectories (used by plot_arx_crosscheck.m).
%
%   arx_crosscheck(run_dir) reads the CSV files written by
%   simulation/python/export_arx_xcheck.py into run_dir (one source run per
%   folder) and, for each input configuration, re-estimates the selected ARX
%   model in ways that share no code with the Python pipeline. The regressor
%   matrix is built here by explicit indexing, with an intercept column.
%   Unconstrained models (positive = 0):
%     (A) solved by QR (MATLAB backslash);
%     (S) solved through the SVD (PINV), a second algorithm;
%     (B) the System Identification Toolbox estimator ARX on an iddata object,
%         with a constant input channel (nb = 1, nk = 0) carrying the intercept.
%         This route is attempted and its failure is recorded: on the project
%         machine the toolbox's shared controllib engine is incomplete
%         (IDDATA/ARXOPTIONS fail; see simulation/matlab/README.md).
%   Models with nonnegative lag coefficients and a free intercept (positive = 1,
%   scikit-learn LinearRegression(positive=True)):
%     (A) data centred on the training means, coefficients by LSQNONNEG,
%         intercept = mean(y) - mean(Phi) * theta;
%     (S) KKT check of the Python solution: worst violation of
%         theta >= 0, g >= 0 and theta .* g = 0, g = Phic' * (Phic*theta - yc),
%         scaled by norm(Phic' * yc).
%   Coefficients, OSA and free-run (FS) trajectories and R2 values are
%   compared with the Python values. FS uses the initial conditions of the
%   Python pipeline, yhat(1:n) = y(1:n), and either the recursion of Section
%   3.6 (fs_delayed = 0) or the authors' one-step-delayed loop (fs_delayed = 1,
%   diagnostic emulation; see sidrepro/narx.py:predict_fs_delayed).
%
%   Toolboxes: core MATLAB for (A) and (S) (LSQNONNEG is core MATLAB);
%   System Identification Toolbox (iddata, arx, arxOptions, polydata) for (B) only.
%   Validated on MATLAB R2025b. Deterministic: no random numbers are used.
%
%   Output: run_dir/matlab_xcheck_results.csv, printed log.

if nargin == 0
    base = fullfile(fileparts(mfilename('fullpath')), '..', 'results', 'run-20261022-08-arx-matlab-xcheck');
    srcs = {'run-20261022-01-arx-narx-paper', 'run-20261022-02-arx-narx-authorsequiv'};
    traj = struct([]);
    for s = 1:numel(srcs)
        fprintf('\n== %s ==\n', srcs{s});
        t = check_run(fullfile(base, srcs{s}));
        [t.source] = deal(srcs{s});
        traj = [traj, t]; %#ok<AGROW>
    end
else
    traj = check_run(run_dir);
end
end

function traj = check_run(run_dir)
if ~isfile(fullfile(run_dir, 'siso_data.csv'))
    error('arx_crosscheck:missing', ['No exported CSV files in %s.\nRun the Python export first ' ...
        '(simulation/python/export_arx_xcheck.py, see simulation/matlab/README.md).'], run_dir);
end
cfgs = {'siso', 'siso_uk', 'miso', 'miso_uk'};
fprintf('MATLAB %s, ident %s\n', version, ver_of('ident'));
try
    opt_default = arxOptions;
    fprintf('arxOptions default InitialCondition: %s\n', string(opt_default.InitialCondition));
    toolbox_ok = true;
catch e
    fprintf('Toolbox route (B) unavailable: %s\n', e.message);
    toolbox_ok = false;
end

rows = {};
traj = struct('source', {}, 'config', {}, 'lag', {}, 'n_train', {}, 'fs_delayed', {}, 'y', {}, ...
    'osa_matlab', {}, 'fs_matlab', {}, 'osa_python', {}, 'fs_python', {}, 'r2_fs_total', {});
for c = 1:numel(cfgs)
    cfg = cfgs{c};
    D = readmatrix(fullfile(run_dir, [cfg '_data.csv']));
    P = readtable(fullfile(run_dir, [cfg '_python.csv']));
    T = readmatrix(fullfile(run_dir, [cfg '_traj.csv']));
    u = D(:, 1:end-1); y = D(:, end);
    m = size(u, 2);
    n = P.lag; uk = P.uk == 1; nt = P.n_train;
    positive = P.positive == 1; delayed = P.fs_delayed == 1;
    th_py = [P.intercept, P{1, startsWith(P.Properties.VariableNames, 'theta_')}]';

    % explicit regressor, k = n+1..nt (1-based), columns as in lag_matrix
    Phi = regressor(u(1:nt, :), y(1:nt), n, uk);
    X = [ones(nt - n, 1), Phi];
    yt = y(n+1:nt);
    kkt = NaN;
    if ~positive
        th_A = X \ yt;                 % (A) QR
        th_S = pinv(X) * yt;           % (S) SVD
    else
        mu = mean(Phi, 1); Phic = Phi - mu; yc = yt - mean(yt);
        b = lsqnonneg(Phic, yc, optimset('TolX', 1e-14));
        th_A = [mean(yt) - mu * b; b];  % (A) NNLS
        bp = th_py(2:end);              % (S) KKT residual of the Python solution
        g = Phic' * (Phic * bp - yc);
        kkt = max([max(-bp, 0); max(-g, 0); abs(bp .* g)]) / norm(Phic' * yc);
        th_S = nan(size(th_py));
    end

    % (B) toolbox ARX, intercept as constant input (unconstrained models only)
    th_B = struct('zero', nan(size(th_py)), 'estimate', nan(size(th_py)));
    if toolbox_ok && ~positive
        z = iddata(y(1:nt), [u(1:nt, :), ones(nt, 1)], 1);
        if uk
            nb = [(n + 1) * ones(1, m), 1]; nk = [zeros(1, m), 0];
        else
            nb = [n * ones(1, m), 1];       nk = [ones(1, m), 0];
        end
        ics = {'zero', 'estimate'};
        for i = 1:2
            sysB = arx(z, [n nb nk], arxOptions('InitialCondition', ics{i}));
            th_B.(ics{i}) = theta_from_idpoly(sysB, n, m, uk);
        end
    end

    % trajectories and R2 from the backslash estimate
    [osa, fs] = simulate(th_A, u, y, n, uk, delayed);
    r = @(a, b) 1 - sum((a - b).^2) / sum((a - mean(a)).^2);
    r2m = [r(y(1:nt), osa(1:nt)), r(y, osa), r(y(1:nt), fs(1:nt)), r(y(nt+1:end), fs(nt+1:end)), r(y, fs)];
    r2p = [P.r2_osa_train, P.r2_osa_total, P.r2_fs_train, P.r2_fs_test, P.r2_fs_total];

    rel = @(a, b) max(abs(a - b)) / max(abs(b));
    res = struct('config', cfg, 'lag', n, 'positive', double(positive), ...
        'fs_delayed', double(delayed), 'n_params', numel(th_py), 'cond_X', cond(X), ...
        'n_coef_zero_matlab', sum(th_A(2:end) == 0), 'kkt_rel_python', kkt, ...
        'theta_maxabs_A', max(abs(th_A - th_py)), 'theta_rel_A', rel(th_A, th_py), ...
        'theta_maxabs_S', max(abs(th_S - th_py)), 'theta_maxabs_A_vs_S', max(abs(th_A - th_S)), ...
        'theta_maxabs_B_zero', max(abs(th_B.zero - th_py)), ...
        'theta_maxabs_B_estimate', max(abs(th_B.estimate - th_py)), ...
        'osa_maxabs', max(abs(osa - T(:, 1))), 'fs_maxabs', max(abs(fs - T(:, 2))), ...
        'r2_maxabs', max(abs(r2m - r2p)), 'r2_fs_total_matlab', r2m(5), 'r2_fs_total_python', r2p(5));
    rows{end+1} = res; %#ok<AGROW>
    traj(end+1) = struct('source', run_dir, 'config', cfg, 'lag', n, 'n_train', nt, ...
        'fs_delayed', delayed, 'y', y, 'osa_matlab', osa, 'fs_matlab', fs, ...
        'osa_python', T(:, 1), 'fs_python', T(:, 2), 'r2_fs_total', r2m(5)); %#ok<AGROW>
    fprintf(['%-8s n=%2d p=%3d pos=%d del=%d cond=%6.1f | theta A %.2e  S %.2e  KKT %.2e  B(zero) %.2e  B(estimate) %.2e | ' ...
             'OSA %.2e  FS %.2e  R2 %.2e | FS R2 total %.10f (py %.10f)\n'], ...
        cfg, n, numel(th_py), positive, delayed, res.cond_X, res.theta_maxabs_A, res.theta_maxabs_S, kkt, ...
        res.theta_maxabs_B_zero, res.theta_maxabs_B_estimate, res.osa_maxabs, res.fs_maxabs, ...
        res.r2_maxabs, r2m(5), r2p(5));
end
writetable(struct2table([rows{:}]), fullfile(run_dir, 'matlab_xcheck_results.csv'));
end

function Phi = regressor(u, y, n, uk)
% Row for time k (1-based, k = n+1..N): [y(k-1..k-n), u1(k-1..k-n), ..., um(k-1..k-n), (u(k,:))]
[N, m] = size(u);
Phi = zeros(N - n, n * (1 + m) + uk * m);
for k = n+1:N
    Phi(k - n, :) = row_at(y, u, k, n, uk, m);
end
end

function r = row_at(yy, u, k, n, uk, m)
r = yy(k-1:-1:k-n)';
for i = 1:m
    r = [r, u(k-1:-1:k-n, i)']; %#ok<AGROW>
end
if uk, r = [r, u(k, :)]; end
end

function th = theta_from_idpoly(sys, n, m, uk)
% Map A(q) y = B(q) u + e to [intercept; y lags; u lags per input; (u_k per input)].
[A, B] = polydata(sys);
th_y = -A(2:n+1)';
th_u = []; th_k = [];
for i = 1:m
    b = B{i};
    th_u = [th_u; b(2:n+1)']; %#ok<AGROW>
    if uk, th_k = [th_k; b(1)]; end %#ok<AGROW>
end
th = [B{m+1}(1); th_y; th_u; th_k];
end

function [osa, fs] = simulate(th, u, y, n, uk, delayed)
% OSA with measured past outputs; FS feeding back predictions, yhat(1:n) = y(1:n).
% delayed: evaluate the regressor of time j = max(k-1, n+1) at step k (authors' loop).
N = numel(y); m = size(u, 2);
osa = y; osa(n+1:end) = [ones(N - n, 1), regressor(u, y, n, uk)] * th;
fs = y;
for k = n+1:N
    j = k;
    if delayed, j = max(k - 1, n + 1); end
    fs(k) = th(1) + row_at(fs, u, j, n, uk, m) * th(2:end);
end
end

function v = ver_of(tb)
s = ver(tb);
if isempty(s), v = 'not found'; else, v = s(1).Version; end
end
