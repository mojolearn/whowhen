function j = ww_json_list(c)
%WW_JSON_LIST  A cellstr (or one char name) as a JSON array of strings, always an array.

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
if ischar(c)
  c = {c};
end
if isa(c, 'string')
  c = cellstr(c);
end
if ~iscellstr(c)
  error('whowhen:TypeError', 'feature names must be text (a cellstr)');
end
parts = cellfun(@ww_json_str, c(:)', 'UniformOutput', false);
j = ['[' ww_join(parts, ', ') ']'];
end
