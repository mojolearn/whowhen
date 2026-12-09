function b = ww_utf8(s)
%WW_UTF8  The UTF-8 bytes of a char row as a uint8 row. Octave keeps char as UTF-8 bytes already;
%   MATLAB keeps UTF-16 code units and converts with unicode2native.

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
s = s(:)';
if isempty(s)
  b = zeros(1, 0, 'uint8');
elseif exist('OCTAVE_VERSION', 'builtin')
  b = uint8(double(s));
else
  b = unicode2native(s, 'UTF-8');
end
end
