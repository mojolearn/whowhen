function ns = ww_timedelta_ns(s)
%WW_TIMEDELTA_NS  A duration written with units ('45s', '90min', '12h', '30D', '2W', '1.5h',
%   '1h30min', '500ms', '10us', '7ns') -> int64 nanoseconds, exactly, as pandas.Timedelta reads it.
%   Months and years are refused: their length varies.
s0 = s;
s = strtrim(s);
sgn = int64(1);
if ~isempty(s) && (s(1) == '-' || s(1) == '+')
  if s(1) == '-', sgn = int64(-1); end
  s = strtrim(s(2:end));
end
tok = regexp(s, '(\d+\.?\d*|\.\d+)\s*([A-Za-z]+)', 'tokens');
whole = regexp(s, '(\d+\.?\d*|\.\d+)\s*([A-Za-z]+)', 'match');
if isempty(tok) || ~strcmp(regexprep(strjoin(whole, ''), '\s', ''), regexprep(s, '\s', ''))
  error('whowhen:ValueError', ['horizon %s: write a number with a unit, for example ''45s'', ' ...
        '''90min'', ''12h'', ''30D'' or ''2W'''], s0);
end
ns = int64(0);
for k = 1:numel(tok)
  num = tok{k}{1};
  u = tok{k}{2};
  switch u
    case {'W', 'w', 'week', 'weeks'}
      f = 604800e9;
    case {'D', 'd', 'day', 'days'}
      f = 86400e9;
    case {'h', 'H', 'hr', 'hour', 'hours'}
      f = 3600e9;
    case {'m', 'min', 'mins', 'minute', 'minutes', 'T'}
      f = 60e9;
    case {'s', 'S', 'sec', 'secs', 'second', 'seconds'}
      f = 1e9;
    case {'ms', 'L', 'milli', 'millis', 'millisecond', 'milliseconds'}
      f = 1e6;
    case {'us', 'U', 'micro', 'micros', 'microsecond', 'microseconds'}
      f = 1e3;
    case {'ns', 'N', 'nano', 'nanos', 'nanosecond', 'nanoseconds'}
      f = 1;
    case {'M', 'Y', 'y', 'month', 'months', 'year', 'years'}
      error('whowhen:ValueError', 'horizon %s: months and years are refused because their length varies', s0);
    otherwise
      error('whowhen:ValueError', 'horizon %s: unknown unit ''%s''', s0, u);
  end
  dot = find(num == '.', 1);
  if isempty(dot)
    ip = num; fp = '';
  else
    ip = num(1:dot-1); fp = num(dot+1:end);
  end
  digits = [ip fp];
  if isempty(digits) || numel(digits) > 15 || str2double(digits) * f >= 9e18
    error('whowhen:ValueError', 'horizon %s is too large', s0);
  end
  mant = int64(str2double(digits));       % at most 15 digits: exact in a double
  p10 = int64(10) ^ numel(fp);
  t = mant * int64(f);
  if mod(t, p10) ~= 0
    error('whowhen:ValueError', 'horizon %s is not a whole number of nanoseconds', s0);
  end
  ns = ns + t / p10;   % exact: divisible
end
ns = sgn * ns;
end
