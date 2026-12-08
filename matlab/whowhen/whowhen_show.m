function whowhen_show(rep)
%WHOWHEN_SHOW  Print a whowhen report (from whowhen_report) readably: the setup, the headline
%   tables (pair tests, by gap, importance, record-wise vs subject-wise validation, time only)
%   and, for each check that did not run, why.
if isfield(rep, 'scorer')
  s = rep.scorer;
  ver = '';
  if isfield(s, 'params') && isfield(s.params, 'version')
    ver = [' ' s.params.version];
  end
  fprintf('scorer: %s%s\n', s.name, ver);
end
if isfield(rep, 'info')
  in = rep.info;
  fprintf('units: %s', val(getf(in, 'n_units')));
  fprintf('   time: %s', val(getf(in, 'time')));
  fprintf('   features: %s\n', val(getf(in, 'features')));
  fprintf('matched on: %s\n', val(getf(in, 'matched_on')));
  fprintf('pair offset: %s (time column scale; nanoseconds for date-times)   horizon: %s\n', ...
          val(getf(in, 'offset')), val(getf(in, 'horizon')));
  fprintf('repeats: %s   random: %s   seed: %s\n', val(getf(in, 'repeats')), ...
          val(getf(in, 'random')), val(getf(in, 'seed')));
end
if isfield(rep, 'pair_tests')
  pt = rep.pair_tests;
  for k = {'reidentification', 'time_order', 'placebo'}
    if isfield(pt, k{1})
      head(['pair test: ' k{1}]);
      table_of(pt.(k{1}), {'features', 'auc', 'lo', 'hi', 'test_rows'});
    end
  end
end
if isfield(rep, 'by_gap')
  head('by gap');
  table_of(rep.by_gap, {'test', 'gap_name', 'gap_lo', 'gap_hi', 'features', 'auc', 'lo', 'hi', 'test_rows'});
end
if isfield(rep, 'importance')
  kinds = fieldnames(rep.importance);
  for k = 1:numel(kinds)
    head(['importance: ' kinds{k}]);
    table_of(rep.importance.(kinds{k}), {'column', 'single_column_auc', 'drop_column_importance', 'all_columns_auc'});
  end
end
for part = {'record_wise', 'temporal_split', 'out_of_time'}
  if isfield(rep, part{1})
    head(['validation: ' part{1}]);
    sets = fieldnames(rep.(part{1}));
    rows = struct('features', {}, 'auc_record_wise', {}, 'auc_subject_wise', {}, 'gap', {}, 'lo', {}, 'hi', {});
    for k = 1:numel(sets)
      v = rep.(part{1}).(sets{k});
      rows(end+1) = struct('features', sets{k}, 'auc_record_wise', getf(v, 'auc_record_wise'), ... %#ok<AGROW>
                           'auc_subject_wise', getf(v, 'auc_subject_wise'), 'gap', getf(v, 'gap'), ...
                           'lo', getf(v, 'lo'), 'hi', getf(v, 'hi'));
    end
    table_of(rows, fieldnames(rows)');
  end
end
if isfield(rep, 'time_only')
  sets = fieldnames(rep.time_only);
  for k = 1:numel(sets)
    v = rep.time_only.(sets{k});
    head(['time only: ' sets{k}]);
    table_of(v.table, {'input', 'auc', 'lo', 'hi'});
    fprintf('gain %s [%s, %s]\n', val(getf(v, 'gain')), val(getf(v, 'gain_lo')), val(getf(v, 'gain_hi')));
  end
end
if isfield(rep, 'skipped') && isstruct(rep.skipped)
  parts = fieldnames(rep.skipped);
  if ~isempty(parts)
    head('not run');
    for k = 1:numel(parts)
      fprintf('  %s: %s\n', parts{k}, rep.skipped.(parts{k}));
    end
  end
end
end

function x = getf(s, f)
if isstruct(s) && isfield(s, f), x = s.(f); else, x = []; end
end

function head(t)
fprintf('\n%s\n', t);
end

function s = val(x)
if ischar(x)
  s = x;
elseif isempty(x)
  s = '-';
elseif iscell(x)
  parts = cellfun(@val, x(:)', 'UniformOutput', false);
  s = strjoin(parts, ', ');
elseif islogical(x)
  if isscalar(x)
    if x, s = 'true'; else, s = 'false'; end
  else
    s = mat2str(x);
  end
elseif isnumeric(x) && isscalar(x)
  if x == round(x) && abs(x) < 1e15
    s = sprintf('%d', x);
  else
    s = sprintf('%.4g', x);
  end
elseif isnumeric(x)
  parts = arrayfun(@val, x(:)', 'UniformOutput', false);
  s = strjoin(parts, ', ');
else
  s = ['<' class(x) '>'];
end
end

function table_of(rows, cols)
% rows: a struct array (or a cell of structs, as jsondecode gives for uneven objects)
if iscell(rows)
  rows = rows(:);
else
  rows = num2cell(rows(:));
end
if isempty(rows)
  fprintf('  (none)\n');
  return;
end
cols = cols(cellfun(@(c) any(cellfun(@(r) isfield(r, c), rows)), cols));
cells = cell(numel(rows) + 1, numel(cols));
cells(1, :) = cols;
for i = 1:numel(rows)
  for j = 1:numel(cols)
    cells{i + 1, j} = val(getf(rows{i}, cols{j}));
  end
end
w = max(cellfun('length', cells), [], 1);
for i = 1:size(cells, 1)
  line = '';
  for j = 1:numel(cols)
    line = [line sprintf('  %-*s', w(j), cells{i, j})]; %#ok<AGROW>
  end
  fprintf('%s\n', line);
end
end
