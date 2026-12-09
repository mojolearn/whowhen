function ns = ww_iso_ns(c, name)
%WW_ISO_NS  ISO 8601 date-time text -> int64 nanoseconds since 1970-01-01 UTC, exactly.
%   Accepts "YYYY-MM-DD", "YYYY-MM-DD HH:MM", "YYYY-MM-DDTHH:MM:SS" (T or space) with an optional
%   fraction of up to 9 digits ".fffffffff" and an optional trailing "Z". Naive times are taken as
%   UTC, as pandas does. Other offsets ("+02:00") and missing values are refused.
%   Integer arithmetic only (days-from-civil, then seconds * 1e9 in int64); no datenum.

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
c = c(:);
n = numel(c);
if n == 0
  ns = zeros(0, 1, 'int64');
  return;
end
s = strtrim(c);
len = cellfun('length', s);
if any(len == 0)
  error('whowhen:ValueError', 'time column ''%s'' has missing values at row %d', name, find(len == 0, 1));
end
hasz = cellfun(@(x) x(end) == 'Z', s);
s(hasz) = cellfun(@(x) x(1:end-1), s(hasz), 'UniformOutput', false);
len = cellfun('length', s);
for k = find(len == 10)'
  s{k} = [s{k} ' 00:00:00'];
end
for k = find(len == 16)'
  s{k} = [s{k} ':00'];
end
len = cellfun('length', s);
bad = len < 19 | (len > 19 & len < 21) | len > 29;
if any(bad)
  k = find(bad, 1);
  error('whowhen:ValueError', 'time column ''%s'': cannot read %s as an ISO 8601 date-time (row %d)', name, c{k}, k);
end
S = char(cellfun(@(x) x(1:19), s, 'UniformOutput', false));
dig = [1:4 6:7 9:10 12:13 15:16 18:19];
ok = all(S(:, dig) >= '0' & S(:, dig) <= '9', 2) & S(:, 5) == '-' & S(:, 8) == '-' ...
     & (S(:, 11) == 'T' | S(:, 11) == ' ') & S(:, 14) == ':' & S(:, 17) == ':';
frac = zeros(n, 1);
long = find(len > 19);
if ~isempty(long)
  F = char(cellfun(@(x) x(20:end), s(long), 'UniformOutput', false));
  F(F == ' ') = '0';
  if size(F, 2) < 10
    F(:, end+1:10) = '0';
  end
  fd = F(:, 2:10);
  ok(long) = ok(long) & F(:, 1) == '.' & all(fd >= '0' & fd <= '9', 2);
  frac(long) = (double(fd) - 48) * (10 .^ (8:-1:0))';
end
if ~all(ok)
  k = find(~ok, 1);
  error('whowhen:ValueError', 'time column ''%s'': cannot read %s as an ISO 8601 date-time (row %d)', name, c{k}, k);
end
D = double(S) - 48;
Y = int64(D(:, 1:4) * [1000; 100; 10; 1]);
M = int64(D(:, 6:7) * [10; 1]);
Dd = int64(D(:, 9:10) * [10; 1]);
h = int64(D(:, 12:13) * [10; 1]);
mi = int64(D(:, 15:16) * [10; 1]);
se = int64(D(:, 18:19) * [10; 1]);
dim = [31 28 31 30 31 30 31 31 30 31 30 31];
Mc = min(max(double(M), 1), 12);
leap = (mod(Y, 4) == 0 & mod(Y, 100) ~= 0) | mod(Y, 400) == 0;
maxd = int64(dim(Mc)') + int64(M == 2 & leap);
ok = M >= 1 & M <= 12 & Dd >= 1 & Dd <= maxd & h < 24 & mi < 60 & se < 60;
if ~all(ok)
  k = find(~ok, 1);
  error('whowhen:ValueError', 'time column ''%s'': %s is not a valid date-time (row %d)', name, c{k}, k);
end
% days from civil (H. Hinnant), proleptic Gregorian, in int64 with floor division
y = Y - int64(M <= 2);
era = fdiv(y, 400);
yoe = y - era * 400;
mp = mod(M + 9, 12);
doy = fdiv(153 * mp + 2, 5) + Dd - 1;
doe = yoe * 365 + fdiv(yoe, 4) - fdiv(yoe, 100) + doy;
days = era * 146097 + doe - 719468;
ns = (days * 86400 + h * 3600 + mi * 60 + se) * int64(1000000000) + int64(frac);
end

function q = fdiv(a, b)
% floor(a / b) for int64 a and a positive integer b, exactly (int64 ./ rounds to nearest)
b = int64(b);
q = a ./ b;
q = q - int64(q .* b > a);
end
