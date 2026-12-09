function data = whowhen_read_csv(path)
%WHOWHEN_READ_CSV  A small CSV reader for the shared cases: a struct of columns in header order.
%   First line = header. Fields are split on commas ("double quotes" around a field are honored,
%   no embedded newlines). Like pandas.read_csv: the cells pandas reads as missing ('' 'NA' 'NaN'
%   'nan' 'null' 'None' 'N/A' ...) are missing; a column is numeric when every other cell parses
%   with str2double; a numeric column of plain integers with no missing cell becomes int64 (pandas
%   int64), else double with NaN; True/False columns with no missing cell become logical; any other
%   column is a cellstr with '' for missing. Floats are parsed by str2double, which is correctly
%   rounded; pandas' default C parser is not guaranteed to be (a one-ulp difference would show).

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
txt = fileread(path);
if numel(txt) >= 3 && all(double(txt(1:3)) == [239 187 191])
  txt = txt(4:end);                 % UTF-8 BOM (Octave)
elseif ~isempty(txt) && double(txt(1)) == 65279
  txt = txt(2:end);                 % BOM (MATLAB)
end
lines = strsplit(txt, char(10));
for k = 1:numel(lines)
  if ~isempty(lines{k}) && lines{k}(end) == char(13)
    lines{k} = lines{k}(1:end-1);
  end
end
lines = lines(~cellfun('isempty', lines));   % pandas skips blank lines
if isempty(lines)
  error('whowhen_read_csv: %s is empty', path);
end
names = split_line(lines{1});
nc = numel(names);
nr = numel(lines) - 1;
cells = cell(nr, nc);
for r = 1:nr
  f = split_line(lines{r + 1});
  if numel(f) ~= nc
    error('whowhen_read_csv: %s line %d has %d fields, the header has %d', path, r + 1, numel(f), nc);
  end
  cells(r, :) = f;
end
na = {'', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan', '1.#IND', '1.#QNAN', ...
      '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'None', 'n/a', 'nan', 'null'};
data = struct();
for j = 1:nc
  name = names{j};
  if ~isvarname(name)
    error('whowhen_read_csv: column name %s is not a valid MATLAB field name', name);
  end
  col = cells(:, j);
  miss = ismember(col, na);
  v = str2double(col);
  good = ~isnan(v) & imag(v) == 0;
  if all(miss | good)
    v = real(v);
    v(miss) = NaN;
    isint = ~any(miss) && nr > 0 && all(~cellfun('isempty', regexp(col, '^[+-]?\d+$', 'once'))) ...
            && all(abs(v) < 2^53);
    if isint
      data.(name) = int64(v);
    else
      data.(name) = v;
    end
  elseif ~any(miss) && all(ismember(col, {'True', 'False', 'TRUE', 'FALSE', 'true', 'false'}))
    data.(name) = ismember(col, {'True', 'TRUE', 'true'});
  else
    col(miss) = {''};
    data.(name) = col;
  end
end
end

function f = split_line(line)
if ~any(line == '"')
  f = strsplit(line, ',', 'CollapseDelimiters', false);
  return;
end
f = {};
cur = '';
q = false;
k = 1;
while k <= numel(line)
  c = line(k);
  if q
    if c == '"'
      if k < numel(line) && line(k + 1) == '"'
        cur(end + 1) = '"';
        k = k + 1;
      else
        q = false;
      end
    else
      cur(end + 1) = c;
    end
  elseif c == '"'
    q = true;
  elseif c == ','
    f{end + 1} = cur;
    cur = '';
  else
    cur(end + 1) = c;
  end
  k = k + 1;
end
f{end + 1} = cur;
end
