function j = ww_json_str(s)
%WW_JSON_STR  s as a JSON string literal (quotes included). Non-ASCII passes through and is
%   encoded to UTF-8 with the whole request.

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
s = s(:)';
s = strrep(s, '\', '\\');
s = strrep(s, '"', '\"');
for c = 0:31
  ch = char(c);
  if any(s == ch)
    s = strrep(s, ch, sprintf('\\u%04x', c));
  end
end
j = ['"' s '"'];
end
