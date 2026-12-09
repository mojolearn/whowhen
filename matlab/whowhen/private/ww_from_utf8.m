function s = ww_from_utf8(b)
%WW_FROM_UTF8  A char row from UTF-8 bytes (inverse of ww_utf8).

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
b = reshape(uint8(b), 1, []);
if isempty(b)
  s = '';
elseif exist('OCTAVE_VERSION', 'builtin')
  s = char(b);
else
  s = native2unicode(b, 'UTF-8');
end
end
