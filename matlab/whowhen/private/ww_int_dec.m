function s = ww_int_dec(v)
%WW_INT_DEC  An integer-class scalar in decimal, exactly (as Python's str() of an int).

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
if abs(double(v)) < 2^53
  s = sprintf('%d', double(v));
  return;
end
% Beyond 2^53 a double cannot hold it: peel digits with integer arithmetic.
neg = v < 0;
ten = cast(10, class(v));
s = '';
while v ~= 0
  q = idivide(v, ten, 'fix');
  d = v - q * ten;
  s = [char('0' + abs(double(d))) s];
  v = q;
end
if neg
  s = ['-' s];
end
end
