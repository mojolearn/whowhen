function msgs = whowhen_compare(got, want, path)
%WHOWHEN_COMPARE  Every difference between two decoded reports, member by member; doubles must
%   be equal bit for bit (NaN payloads and the sign of zero included). Empty = equal.

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
msgs = {};
if ~strcmp(class(got), class(want))
  msgs{end + 1} = sprintf('%s: class %s, expected %s', path, class(got), class(want));
  return;
end
if ~isequal(size(got), size(want))
  msgs{end + 1} = sprintf('%s: size %s, expected %s', path, mat2str(size(got)), mat2str(size(want)));
  return;
end
if isstruct(got)
  fg = fieldnames(got);
  fw = fieldnames(want);
  if ~isequal(fg(:), fw(:))
    msgs{end + 1} = sprintf('%s: members {%s}, expected {%s}', path, sprintf('%s ', fg{:}), sprintf('%s ', fw{:}));
    return;
  end
  for k = 1:numel(got)
    for i = 1:numel(fg)
      if numel(got) > 1
        p = sprintf('%s(%d).%s', path, k, fg{i});
      else
        p = sprintf('%s.%s', path, fg{i});
      end
      msgs = [msgs, whowhen_compare(got(k).(fg{i}), want(k).(fg{i}), p)]; %#ok<AGROW>
    end
  end
elseif iscell(got)
  for k = 1:numel(got)
    msgs = [msgs, whowhen_compare(got{k}, want{k}, sprintf('%s{%d}', path, k))]; %#ok<AGROW>
  end
elseif isa(got, 'double')
  if ~isreal(got) || ~isreal(want) || ~isequal(typecast(got(:), 'uint64'), typecast(want(:), 'uint64'))
    msgs{end + 1} = sprintf('%s: %s, expected %s', path, mat2str(got, 17), mat2str(want, 17));
  end
elseif ~isequal(got, want)
  if ischar(got)
    msgs{end + 1} = sprintf('%s: ''%s'', expected ''%s''', path, got, want);
  else
    msgs{end + 1} = sprintf('%s: differs', path);
  end
end
end
