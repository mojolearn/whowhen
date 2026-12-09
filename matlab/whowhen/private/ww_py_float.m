function s = ww_py_float(x)
%WW_PY_FLOAT  x as Python's str()/repr() writes a float: the shortest decimal that reads back to x,
%   positional for exponents -4 .. 15 ("17.0", "0.001"), else scientific ("1e+16", "1.5e-05").
%   The shortest digits come from sprintf('%.<p>e') for the smallest p that round-trips; at an
%   exact power of two the two may in rare cases pick a different shortest digit string than
%   Python's correctly rounded choice (documented limitation).

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
x = double(x);
if isnan(x)
  s = 'nan'; return;
end
if isinf(x)
  if x > 0, s = 'inf'; else, s = '-inf'; end
  return;
end
if x == 0
  if 1 / x < 0, s = '-0.0'; else, s = '0.0'; end
  return;
end
for p = 1:17
  e = sprintf(sprintf('%%.%de', p - 1), x);
  if str2double(e) == x
    break;
  end
end
neg = e(1) == '-';
if neg
  e = e(2:end);
end
k = find(e == 'e' | e == 'E', 1);
digits = strrep(e(1:k-1), '.', '');
ex = str2double(e(k+1:end));
digits = regexprep(digits, '0+$', '');
if isempty(digits)
  digits = '0';
end
n = numel(digits);
if ex >= -4 && ex < 16
  if ex >= 0
    if n <= ex + 1
      s = [digits repmat('0', 1, ex + 1 - n) '.0'];
    else
      s = [digits(1:ex+1) '.' digits(ex+2:end)];
    end
  else
    s = ['0.' repmat('0', 1, -ex - 1) digits];
  end
else
  if n > 1
    m = [digits(1) '.' digits(2:end)];
  else
    m = digits;
  end
  if ex < 0, sg = '-'; else, sg = '+'; end
  s = sprintf('%se%s%02d', m, sg, abs(ex));
end
if neg
  s = ['-' s];
end
end
