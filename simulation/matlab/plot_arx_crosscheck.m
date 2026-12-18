%PLOT_ARX_CROSSCHECK  Plots of the MATLAB ARX cross-check (run 08). Press Run.
%
%   Re-runs arx_crosscheck (no argument: both source runs, PW = run 01 and
%   AE = run 02), then draws
%     Figure 1: data and free-run (FS) simulation of the selected ARX models,
%               MATLAB estimate against the Python pipeline, 2 pipelines x 4 configurations;
%     Figure 2: |FS MATLAB - FS Python| per sample, log scale.
%   Both are saved to simulation/figures/matlab_xcheck_*.{png,pdf} and, in the MATLAB
%   desktop, shown on screen. Works from any current folder. Reads only the CSV files of
%   run 08 (included in the package); the data file and Python are not needed.
%
%   Toolboxes: core MATLAB only. Validated on MATLAB R2025b. Deterministic.

here = fileparts(mfilename('fullpath'));
addpath(here);
figdir = fullfile(here, '..', 'figures');
if ~isfolder(figdir), mkdir(figdir); end

traj = arx_crosscheck();   % prints the cross-check log and rewrites matlab_xcheck_results.csv (deterministic)

% Save first, each from its own hidden figure, then show. On R2025b, exportgraphics
% occasionally fails in its clean-up step ("NumericRuler/set: Invalid or deleted object")
% and can delete open figures; drawing a fresh figure per attempt makes a retry possible
% and keeps the on-screen figures out of the export.
names = {'matlab_xcheck_freerun', 'matlab_xcheck_difference'};
draw = {@draw_freerun, @draw_difference};
for i = 1:2
    save_figure(@() draw{i}(traj, 'off'), fullfile(figdir, names{i}));
end
fprintf('\nSaved %s and %s (.png, .pdf) in %s\n', names{:}, figdir);
if usejava('desktop')
    for i = 1:2, draw{i}(traj, 'on'); end
end

function f = draw_freerun(traj, visible)
[pipes, cfgs, labels] = layout();
c_ml = [0.85 0.33 0.10]; c_py = [0.00 0.45 0.74];
f = figure('Name', 'ARX cross-check: free run', 'Color', 'w', 'Visible', visible, ...
    'Units', 'centimeters', 'Position', [1 1 36 14]);
tl = tiledlayout(f, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
for p = 1:2
    for c = 1:4
        t = pick(traj, pipes{p, 1}, cfgs{c});
        ax = nexttile(tl);
        k = 0:numel(t.y) - 1;
        plot(ax, k, t.y, 'k-', 'LineWidth', 0.6); hold(ax, 'on');
        plot(ax, k, t.fs_matlab, '-', 'Color', c_ml, 'LineWidth', 1.0);
        plot(ax, k, t.fs_python, '--', 'Color', c_py, 'LineWidth', 1.0);
        xline(ax, t.n_train - 0.5, ':', 'Color', [0.4 0.4 0.4]);
        hold(ax, 'off'); grid(ax, 'on'); xlim(ax, [0 numel(t.y) - 1]);
        title(ax, sprintf('%s, %s: lag %d, FS R^2 %.3f', pipes{p, 2}, labels{c}, t.lag, t.r2_fs_total), ...
            'FontWeight', 'normal', 'FontSize', 9);
        if c == 1, ylabel(ax, 'normalised output'); end
        if p == 2, xlabel(ax, 'day after the static period'); end
    end
end
lg = legend(nexttile(tl, 1), {'data', 'free run, MATLAB', 'free run, Python', 'train | test'}, ...
    'Orientation', 'horizontal');
lg.Layout.Tile = 'south';
title(tl, 'Selected ARX models: MATLAB re-estimate vs Python pipeline (curves coincide)');
end

function f = draw_difference(traj, visible)
[pipes, cfgs, labels] = layout();
floor_ = 1e-18;   % exact zeros are drawn at this floor so that they appear on the log axis
f = figure('Name', 'ARX cross-check: |MATLAB - Python|', 'Color', 'w', 'Visible', visible, ...
    'Units', 'centimeters', 'Position', [2 2 36 14]);
tl = tiledlayout(f, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
for p = 1:2
    for c = 1:4
        t = pick(traj, pipes{p, 1}, cfgs{c});
        ax = nexttile(tl);
        d = abs(t.fs_matlab - t.fs_python);
        semilogy(ax, 0:numel(d) - 1, max(d, floor_), '.', 'Color', [0.85 0.33 0.10], 'MarkerSize', 4);
        grid(ax, 'on'); ylim(ax, [floor_ 1e-10]); xlim(ax, [0 numel(d) - 1]);
        title(ax, sprintf('%s, %s: max %.1e', pipes{p, 2}, labels{c}, max(d)), ...
            'FontWeight', 'normal', 'FontSize', 9);
        if c == 1, ylabel(ax, '|FS_{MATLAB} - FS_{Python}|'); end
        if p == 2, xlabel(ax, 'day after the static period'); end
    end
end
title(tl, sprintf('Free-run difference between the implementations (zeros drawn at %.0e)', floor_));
end

function [pipes, cfgs, labels] = layout()
pipes = {'run-20261022-01-arx-narx-paper', 'PW (run 01)'; 'run-20261022-02-arx-narx-authorsequiv', 'AE (run 02)'};
cfgs = {'siso', 'siso_uk', 'miso', 'miso_uk'};
labels = {'SISO', 'SISO+u_k', 'MISO', 'MISO+u_k'};
end

function t = pick(traj, source, cfg)
t = traj(strcmp({traj.source}, source) & strcmp({traj.config}, cfg));
end

function save_figure(make, stem)
% Vector PDF and PNG from a freshly drawn hidden figure; up to three attempts.
for attempt = 1:3
    g = make();
    try
        drawnow;
        exportgraphics(g, [stem '.pdf'], 'ContentType', 'vector');
        if ~isvalid(g), error('figure deleted during PDF export'); end
        drawnow;
        exportgraphics(g, [stem '.png'], 'Resolution', 200);
        if isvalid(g), close(g); end
        return
    catch e
        if isvalid(g), close(g); end
        fprintf('Export attempt %d of %s failed (%s); retrying.\n', attempt, stem, e.message);
    end
end
error('plot_arx_crosscheck:export', 'Could not export %s after 3 attempts.', stem);
end
