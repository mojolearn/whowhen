function v = whowhen_decode(v)
%WHOWHEN_DECODE  Turn every "f64:<16 hex digits>" text in a jsondecode'd value into its exact double.
%   The core writes every float as the big-endian hex of its IEEE-754 bits (JSON text cannot
%   carry every double exactly, nor NaN). hex2num reads that hex in both MATLAB and Octave.
%   A cell whose members all decode to scalar doubles becomes a numeric array of the same shape
%   (jsondecode gives N x 1), so rep.info.offset is a 2 x 1 double.
%
%   rep = whowhen_decode(jsondecode(text))

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
if ischar(v)
  if numel(v) == 20 && strncmp(v, 'f64:', 4)
    v = hex2num(v(5:20));
  end
elseif iscell(v)
  for k = 1:numel(v)
    v{k} = whowhen_decode(v{k});
  end
  if ~isempty(v) && all(cellfun(@(x) isa(x, 'double') && isscalar(x), v(:)))
    v = reshape([v{:}], size(v));
  end
elseif isstruct(v)
  f = fieldnames(v);
  for k = 1:numel(v)
    for i = 1:numel(f)
      v(k).(f{i}) = whowhen_decode(v(k).(f{i}));
    end
  end
end
end
