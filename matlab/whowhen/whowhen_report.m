function [rep, text] = whowhen_report(data, varargin)
%WHOWHEN_REPORT  Run every whowhen check a table supports, through the compiled core libwhowhen.
%
%   rep = whowhen_report(data, 'unit', U, 'time', T, 'event', E, 'features', F, 'horizon', H, ...
%                        'repeats', 3, 'random', false, 'n_pairs', 20000)
%   [rep, text] = whowhen_report(...)   also returns the core's report JSON text.
%
%   data      a scalar struct of equal-length columns (field order = column order): numeric,
%             logical or integer vectors, or cellstr (text; '' is a missing value). In MATLAB a
%             table is accepted too (string, categorical and datetime variables included).
%   unit      name of the unit column (required). Missing units are refused.
%   time      name of the time column, or [] for a table whose rows are not ordered in time.
%             Numeric, or date-times: a cellstr of ISO 8601 text ("2024-01-02T12:00:00" or
%             "2024-01-02 12:00:00", naive = UTC) or a MATLAB datetime.
%   event     name of the event column (nonzero where the event happens; NaN counts as 0), or [].
%   features  [] (whowhen picks), a cellstr of column names ({'whowhenall'} ranks every column),
%             or a struct whose fields are named sets of names (struct('raw', {{'hr'}}, ...)).
%   horizon   [] or, for forecasting, how far ahead the event is predicted: a number in the time
%             column's scale, or for date-times text with a unit ('45s', '90min', '12h', '30D',
%             '2W', also 'ms', 'us', 'ns'; months and years are refused).
%   repeats   how many times every check runs (default 3).
%   random    false (default): fixed unit groups, seed 0. true: held-out units drawn at random
%             from a seed drawn here with randi (or given with 'seed', S); the report records it.
%   n_pairs   the most row pairs each run uses (default 20000).
%   lib, mojolearn   paths of libwhowhen and libmojolearn_core; default from the environment
%             variables WHOWHEN_LIB and MOJOLEARN_CORE_LIB, else lib/ next to this file.
%
%   rep is the report JSON decoded with jsondecode, every "f64:<hex>" float turned into its exact
%   double (see whowhen_decode). A refusal of the core is raised as an error with identifier
%   whowhen:ValueError, whowhen:KeyError or whowhen:TypeError. Print it with whowhen_show(rep).
%
%   The inputs are built exactly as whowhen's Python package builds them (src/whowhen/_native.py
%   and panel.py), so both give the same numbers bit for bit: rows with a repeated (unit, time)
%   are dropped (first kept), rows are stably sorted by (unit, time), units are coded in sorted
%   order (numbers by value, text by UTF-8 bytes), text columns are coded in order of first
%   appearance in the sorted rows, and unit labels are written as Python's str() writes them.
%   Known limits: a double unit column is labeled like a Python float ("17.0"), so pass integer
%   ids as an integer class (int32, int64) to get "17"; a single column is widened to double
%   first; a MATLAB categorical column is coded by first appearance, not by its category order.

opt = struct('unit', [], 'time', [], 'event', [], 'features', [], 'horizon', [], 'repeats', 3, ...
             'random', false, 'n_pairs', 20000, 'seed', [], 'lib', '', 'mojolearn', '');
if mod(numel(varargin), 2) ~= 0
  error('whowhen:TypeError', 'whowhen_report: options come as name, value pairs');
end
for k = 1:2:numel(varargin)
  nm = varargin{k};
  if isa(nm, 'string'), nm = char(nm); end
  if ~ischar(nm) || ~isfield(opt, lower(nm))
    error('whowhen:TypeError', 'whowhen_report: unknown option %s', disp_name(nm));
  end
  opt.(lower(nm)) = varargin{k+1};
end
unit = name_or_empty(opt.unit, 'unit');
tname = name_or_empty(opt.time, 'time');
ename = name_or_empty(opt.event, 'event');
if isempty(unit)
  error('whowhen:TypeError', 'whowhen_report: ''unit'' names the unit column and is required');
end

if isa(data, 'table')
  data = table2struct(data, 'ToScalar', true);
end
if ~isstruct(data) || ~isscalar(data)
  error('whowhen:TypeError', 'whowhen_report: data must be a scalar struct of columns (or a table in MATLAB)');
end
names = fieldnames(data);
for c = {unit, tname, ename}
  if ~isempty(c{1}) && ~isfield(data, c{1})
    error('whowhen:KeyError', 'column ''%s'' is not in the table', c{1});
  end
end
cols = struct('kind', {}, 'x', {}, 'miss', {});
n = [];
for j = 1:numel(names)
  col = column_of(data.(names{j}), names{j});
  if isempty(n)
    n = numel(col.x);
  elseif numel(col.x) ~= n
    error('whowhen:ValueError', 'column ''%s'' has %d rows, the first column has %d', names{j}, numel(col.x), n);
  end
  cols(j) = col;
end
if isempty(n) || n == 0
  error('whowhen:ValueError', 'the table has no rows');
end
idx = @(c) find(strcmp(names, c), 1);

% ---- unit: codes in sorted order, labels as Python's str()
U = cols(idx(unit));
if any(U.miss)
  error('whowhen:ValueError', 'unit column ''%s'' has missing values (row %d)', unit, find(U.miss, 1));
end
[code, labels] = unit_codes(U);

% ---- time
isdt = false;
tkey = [];
if ~isempty(tname)
  T = cols(idx(tname));
  switch T.kind
    case 'text'
      tkey = ww_iso_ns(T.x, tname);
      isdt = true;
    case 'datetime'
      if any(T.miss)
        error('whowhen:ValueError', 'time column ''%s'' has missing values (row %d)', tname, find(T.miss, 1));
      end
      tkey = T.x;
      isdt = true;
    otherwise
      tkey = double(T.x);
  end
end

% ---- event
ev = [];
if ~isempty(ename)
  E = cols(idx(ename));
  if ~any(strcmp(E.kind, {'num', 'int', 'logical'}))
    error('whowhen:TypeError', 'event column ''%s'' must be numeric or logical', ename);
  end
  ev = double(E.x);
end

% ---- rows: drop repeated (unit, time) keeping the first, stable sort by (unit, time)
if isempty(tkey)
  [~, p] = sort(code);
else
  [~, p1] = sort(tkey);
  [~, p2] = sort(code(p1));
  p = p1(p2);
  cs = code(p);
  ts = tkey(p);
  same = cs(2:end) == cs(1:end-1) & ts(2:end) == ts(1:end-1);
  if isfloat(ts)
    same = same | (cs(2:end) == cs(1:end-1) & isnan(ts(2:end)) & isnan(ts(1:end-1)));
  end
  p = p([true; ~same(:)]);
end
code = code(p);
if ~isempty(tkey), tkey = tkey(p); end
if ~isempty(ev), ev = ev(p); end

% ---- every other column, in table order
arrays = {};
cjson = {};
for j = 1:numel(names)
  if any(strcmp(names{j}, {unit, tname, ename}))
    continue;
  end
  C = cols(j);
  switch C.kind
    case {'num', 'int', 'logical'}
      a = double(C.x(p));
      numeric = true;
    otherwise
      a = factorize(C.x(p), C.miss(p));
      numeric = false;
  end
  arrays{end+1} = a; %#ok<AGROW>
  cjson{end+1} = sprintf('{"name": %s, "numeric": %s}', ww_json_str(names{j}), tf(numeric)); %#ok<AGROW>
end

% ---- features
f = opt.features;
if (isnumeric(f) || ischar(f)) && isempty(f)
  fjson = 'null';
elseif isstruct(f)
  if ~isscalar(f)
    error('whowhen:TypeError', 'features: a struct of named sets must be scalar');
  end
  fn = fieldnames(f);
  parts = cell(1, numel(fn));
  for k = 1:numel(fn)
    parts{k} = [ww_json_str(fn{k}) ': ' ww_json_list(f.(fn{k}))];
  end
  fjson = ['{' ww_join(parts, ', ') '}'];
else
  fjson = ww_json_list(f);
end

% ---- horizon
hjson = '';
h = opt.horizon;
if isa(h, 'string'), h = char(h); end
if ~isempty(h)
  if isempty(tname)
    error('whowhen:ValueError', 'an offset or a horizon needs a time column');
  end
  if isdt
    if ~ischar(h)
      error('whowhen:TypeError', ['time column ''%s'' is a datetime, so offsets need a unit, ' ...
            'for example ''6h'' or ''30D''; got %s'], tname, num2str(h));
    end
    hval = double(ww_timedelta_ns(h));
    htxt = h;
  elseif ischar(h)
    hval = str2double(h);
    if isnan(hval)
      error('whowhen:ValueError', 'horizon %s is not a number in the time column''s scale', h);
    end
    htxt = h;
  elseif isnumeric(h) && isscalar(h) && isreal(h)
    hval = double(h);
    if isinteger(h)
      htxt = ww_int_dec(h);
    else
      htxt = ww_py_float(h);
    end
  else
    error('whowhen:TypeError', 'horizon must be a number or text with a unit');
  end
  hjson = sprintf(', "horizon": "f64:%s", "horizon_text": %s', lower(num2hex(hval)), ww_json_str(htxt));
end

% ---- seed
rnd = logical(opt.random);
if rnd
  if isempty(opt.seed)
    seed = randi([0, 2^31 - 1]);
  else
    seed = double(opt.seed);
  end
else
  seed = 0;
end

% ---- libraries
[libpath, mojo] = libraries(opt);

req = sprintf(['{"unit_name": %s, "time_name": %s, "event_name": %s, "datetime": %s, ' ...
               '"columns": [%s], "features": %s, "repeats": %d, "random": %s, "seed": %d, ' ...
               '"n_pairs": %d, "mojolearn": %s%s}'], ...
              ww_json_str(unit), json_name(tname), json_name(ename), tf(isdt), ...
              ww_join(cjson, ', '), fjson, round(double(opt.repeats)), tf(rnd), round(seed), ...
              round(double(opt.n_pairs)), ww_json_str(mojo), hjson);

lab = cellfun(@ww_utf8, labels(:)', 'UniformOutput', false);
lens = cellfun('length', lab);
blob = [zeros(1, 0, 'uint8') lab{:}];
offsets = int64([0 cumsum(lens)])';
if isempty(tkey)
  targ = [];
elseif isdt
  targ = int64(tkey(:));
else
  targ = double(tkey(:));
end
[status, bytes] = whowhen_mex(libpath, ww_utf8(req), int64(code(:)), blob, offsets, targ, ev(:), arrays);
text = ww_from_utf8(bytes);
if status ~= 0
  kind = strtok(text, ':');
  if any(strcmp(kind, {'ValueError', 'KeyError', 'TypeError'}))
    error(['whowhen:' kind], '%s', text);
  end
  error('whowhen:refused', '%s', text);
end
rep = whowhen_decode(jsondecode(text));
end


function s = disp_name(x)
if ischar(x), s = x; else, s = ['<' class(x) '>']; end
end

function s = name_or_empty(x, what)
if isa(x, 'string'), x = char(x); end
if isempty(x)
  s = '';
elseif ischar(x) && size(x, 1) == 1
  s = x;
else
  error('whowhen:TypeError', 'whowhen_report: ''%s'' must be a column name (char) or []', what);
end
end

function s = tf(b)
if b, s = 'true'; else, s = 'false'; end
end

function s = json_name(x)
if isempty(x), s = 'null'; else, s = ww_json_str(x); end
end

function col = column_of(x, name)
% One column as kind ('num', 'int', 'logical', 'text', 'datetime'), values x (a column) and miss.
if isa(x, 'string')
  m = ismissing(x);
  x = cellstr(x);
  x(m) = {''};
elseif isa(x, 'categorical')
  m = isundefined(x);
  x = cellstr(x);
  x(m) = {''};
end
if isa(x, 'datetime')
  x = x(:);
  m = isnat(x);
  if ~isempty(x.TimeZone)
    x.TimeZone = 'UTC';
  end
  v = zeros(numel(x), 1, 'int64');
  ok = ~m;
  [Y, M, D] = ymd(x(ok));
  [hh, mm, ss] = hms(x(ok));
  % whole seconds through the exact ISO path; the fraction to the nearest nanosecond
  whole = floor(ss);
  iso = arrayfun(@(a, b, c, d, e, f) sprintf('%04d-%02d-%02d %02d:%02d:%02d', a, b, c, d, e, f), ...
                 Y, M, D, hh, mm, whole, 'UniformOutput', false);
  v(ok) = ww_iso_ns(iso, name) + int64(round((ss - whole) * 1e9));
  col = struct('kind', 'datetime', 'x', v, 'miss', m);
elseif iscell(x) && iscellstr(x) && all(cellfun('size', x, 1) <= 1)
  x = x(:);
  m = cellfun('isempty', x);
  x(m) = {''};
  col = struct('kind', 'text', 'x', {x}, 'miss', m);
elseif iscell(x)
  x = x(:);
  m = false(numel(x), 1);
  for k = 1:numel(x)
    e = x{k};
    if ischar(e) && size(e, 1) <= 1
      m(k) = isempty(e);
      x{k} = reshape(e, 1, []);
    elseif isa(e, 'string') && isscalar(e) && ~ismissing(e)
      x{k} = char(e);
      m(k) = isempty(x{k});
    elseif isempty(e) || (isnumeric(e) && isscalar(e) && isnan(e)) || (isa(e, 'string') && ismissing(e))
      m(k) = true;
      x{k} = '';
    else
      error('whowhen:TypeError', 'column ''%s'': a cell column must hold text (row %d)', name, k);
    end
  end
  col = struct('kind', 'text', 'x', {x}, 'miss', m);
elseif islogical(x)
  col = struct('kind', 'logical', 'x', x(:), 'miss', false(numel(x), 1));
elseif isinteger(x)
  col = struct('kind', 'int', 'x', x(:), 'miss', false(numel(x), 1));
elseif isnumeric(x) && isreal(x)
  x = double(x(:));
  col = struct('kind', 'num', 'x', x, 'miss', isnan(x));
else
  error('whowhen:TypeError', 'column ''%s'': a column must be numeric, logical, a cellstr or (MATLAB) string/categorical/datetime; got %s', name, class(x));
end
end

function [code, labels] = unit_codes(U)
% Codes 0..n-1 in sorted order of the unit values; labels as Python's str().
switch U.kind
  case 'text'
    [u, ~, j] = unique(U.x);
    if exist('OCTAVE_VERSION', 'builtin')
      rank = (1:numel(u))';               % Octave char is UTF-8 bytes: unique sorted by bytes
    else
      keys = cellfun(@(s) char(ww_utf8(s)), u, 'UniformOutput', false);
      [~, ord] = sort(keys);              % one char per byte: sorted by UTF-8 bytes
      rank = zeros(numel(u), 1);
      rank(ord) = 1:numel(u);
      u = u(ord);
    end
    code = rank(j(:)) - 1;
    labels = u(:);
  case 'datetime'
    error('whowhen:TypeError', 'a datetime unit column is not supported');
  otherwise
    [u, ~, j] = unique(U.x);
    code = j(:) - 1;
    labels = cell(numel(u), 1);
    for k = 1:numel(u)
      if strcmp(U.kind, 'logical')
        if u(k), labels{k} = 'True'; else, labels{k} = 'False'; end
      elseif strcmp(U.kind, 'int')
        labels{k} = ww_int_dec(u(k));
      else
        labels{k} = ww_py_float(u(k));
      end
    end
end
code = int64(code);
end

function codes = factorize(x, miss)
% Codes 0, 1, 2, ... in order of first appearance (pandas.factorize); NaN where missing.
n = numel(miss);
codes = nan(n, 1);
ok = find(~miss(:));
if isempty(ok)
  return;
end
[~, ~, j] = unique(x(ok));
j = j(:);
[js, ord] = sort(j);                      % stable: first row of each value leads its run
lead = [true; js(2:end) ~= js(1:end-1)];
first = zeros(max(j), 1);
first(js(lead)) = ord(lead);
[~, byfirst] = sort(first);
rank = zeros(numel(first), 1);
rank(byfirst) = 0:numel(first) - 1;
codes(ok) = rank(j);
end

function [libpath, mojo] = libraries(opt)
here = fileparts(mfilename('fullpath'));
if ismac(), ext = 'dylib'; else, ext = 'so'; end
libpath = char(opt.lib);
if isempty(libpath), libpath = getenv('WHOWHEN_LIB'); end
if isempty(libpath), libpath = fullfile(here, 'lib', ['libwhowhen.' ext]); end
mojo = char(opt.mojolearn);
if isempty(mojo), mojo = getenv('MOJOLEARN_CORE_LIB'); end
if isempty(mojo), mojo = fullfile(here, 'lib', ['libmojolearn_core.' ext]); end
if ~exist(libpath, 'file')
  error('whowhen:lib', 'libwhowhen not found at %s; set WHOWHEN_LIB', libpath);
end
if ~exist(mojo, 'file')
  error('whowhen:lib', 'libmojolearn_core not found at %s; set MOJOLEARN_CORE_LIB', mojo);
end
end
