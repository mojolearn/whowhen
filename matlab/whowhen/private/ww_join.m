function s = ww_join(c, sep)
%WW_JOIN  strjoin that also takes an empty cell (Octave's strjoin errors on one).
if isempty(c)
  s = '';
else
  s = strjoin(c(:)', sep);
end
end
