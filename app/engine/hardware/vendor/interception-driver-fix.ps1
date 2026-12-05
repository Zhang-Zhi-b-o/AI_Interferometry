# Keyboard-only adaptation of interception-driver-fix v0.5.2 src/core.hpp.
# Copyright (c) 2025 Hygor Ostrowskij de Morais. BSD-3-Clause, see adjacent LICENSE.
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
public static class MicrometerChannelAliases {
    [StructLayout(LayoutKind.Sequential)] struct UnicodeString {
        public ushort Length, MaximumLength;
        public IntPtr Buffer;
    }
    [StructLayout(LayoutKind.Sequential)] struct ObjectAttributes {
        public uint Length;
        public IntPtr RootDirectory, ObjectName;
        public uint Attributes;
        public IntPtr SecurityDescriptor, SecurityQualityOfService;
    }
    [StructLayout(LayoutKind.Sequential)] struct Luid { public uint Low; public int High; }
    [StructLayout(LayoutKind.Sequential)] struct TokenPrivileges {
        public uint Count;
        public Luid Luid;
        public uint Attributes;
    }
    [DllImport("advapi32", SetLastError=true)]
    static extern bool OpenProcessToken(IntPtr process, uint access, out IntPtr token);
    [DllImport("advapi32", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool LookupPrivilegeValue(string system, string name, out Luid luid);
    [DllImport("advapi32", SetLastError=true)]
    static extern bool AdjustTokenPrivileges(IntPtr token, bool disable, ref TokenPrivileges privileges,
                                             uint length, IntPtr previous, IntPtr returned);
    [DllImport("kernel32")] static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32")] static extern bool CloseHandle(IntPtr handle);
    [DllImport("ntdll")] static extern int NtCreateSymbolicLinkObject(out IntPtr handle, uint access,
                                          ref ObjectAttributes attributes, ref UnicodeString target);
    [DllImport("ntdll")] static extern int NtClose(IntPtr handle);
    static UnicodeString Text(string text) {
        return new UnicodeString {Length=checked((ushort)(text.Length*2)),
            MaximumLength=checked((ushort)((text.Length+1)*2)), Buffer=Marshal.StringToHGlobalUni(text)};
    }
    static void EnablePrivilege() {
        IntPtr token;
        if (!OpenProcessToken(GetCurrentProcess(), 0x28, out token))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        try {
            Luid luid;
            if (!LookupPrivilegeValue(null, "SeCreatePermanentPrivilege", out luid))
                throw new Win32Exception(Marshal.GetLastWin32Error());
            var privileges = new TokenPrivileges {Count=1, Luid=luid, Attributes=2};
            bool ok=AdjustTokenPrivileges(token, false, ref privileges, 0, IntPtr.Zero, IntPtr.Zero);
            int error=Marshal.GetLastWin32Error();
            if (!ok || error!=0) throw new Win32Exception(error);
        } finally { CloseHandle(token); }
    }
    public static void Apply() {
        EnablePrivilege();
        for (int index=10; index<1000; index++) {
            var name=Text(@"\Device\KeyboardClass"+index);
            var target=Text(@"\Device\KeyboardClass"+(index%10));
            IntPtr namePointer=Marshal.AllocHGlobal(Marshal.SizeOf(typeof(UnicodeString)));
            try {
                Marshal.StructureToPtr(name, namePointer, false);
                var attributes=new ObjectAttributes {Length=(uint)Marshal.SizeOf(typeof(ObjectAttributes)),
                    ObjectName=namePointer, Attributes=0x90};
                IntPtr handle;
                int status=NtCreateSymbolicLinkObject(out handle, 0xF0001, ref attributes, ref target);
                if (status>=0) NtClose(handle);
                // Never replace existing real devices or aliases.
                else if (status!=unchecked((int)0xC0000035) && status!=unchecked((int)0xC0000024))
                    throw new Exception("NtCreateSymbolicLinkObject: 0x"+status.ToString("X8"));
            } finally {
                Marshal.FreeHGlobal(namePointer);
                Marshal.FreeHGlobal(name.Buffer);
                Marshal.FreeHGlobal(target.Buffer);
            }
        }
    }
}
'@
[MicrometerChannelAliases]::Apply()
