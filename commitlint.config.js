const englishSubjectPattern = /^[a-z][a-z0-9 ,./()'_-]*$/;

export default {
  extends: ["@commitlint/config-conventional"],
  plugins: [
    {
      rules: {
        "subject-english-only": ({ subject }) => {
          if (!subject) {
            return [true];
          }

          const isValid = englishSubjectPattern.test(subject);

          return [
            isValid,
            "subject must start with a lowercase English letter and contain only lowercase English text, numbers, spaces, and basic punctuation",
          ];
        },
      },
    },
  ],
  rules: {
    "type-enum": [
      2,
      "always",
      [
        "feat",
        "fix",
        "docs",
        "style",
        "refactor",
        "perf",
        "test",
        "build",
        "ci",
        "chore",
        "revert",
      ],
    ],
    "type-empty": [2, "never"],
    "subject-empty": [2, "never"],
    "subject-case": [2, "always", ["lower-case"]],
    "header-max-length": [2, "always", 72],
    "subject-english-only": [2, "always"],
  },
};
