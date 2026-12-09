function s = ww_join(c, sep)
%WW_JOIN  strjoin that also takes an empty cell (Octave's strjoin errors on one).

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
if isempty(c)
  s = '';
else
  s = strjoin(c(:)', sep);
end
end
