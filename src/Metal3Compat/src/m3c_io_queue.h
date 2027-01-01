// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Daniel Cook (cook0001). All Rights Reserved.

#ifndef M3C_IO_QUEUE_H
#define M3C_IO_QUEUE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

API_AVAILABLE(macos(13.0))
@interface M3CIOFileHandle : NSObject <MTLIOFileHandle>
@property (nullable, copy, atomic) NSString *label;
@property (nonatomic, readonly) int fileDescriptor;
@property (nonatomic, readonly) uint64_t fileSize;
@property (nonatomic, readonly) BOOL isCompressed;
@property (nonatomic, readonly) MTLIOCompressionMethod compressionMethod;
- (nullable instancetype)initWithURL:(NSURL *)url
                          compressed:(BOOL)compressed
                   compressionMethod:(MTLIOCompressionMethod)method
                               error:(NSError **)error;
- (BOOL)readBytes:(void *)dst length:(size_t)length atOffset:(uint64_t)offset error:(NSError **)error;
@end

API_AVAILABLE(macos(13.0))
@interface M3CIOCommandQueue : NSObject <MTLIOCommandQueue>
@property (nullable, copy, atomic) NSString *label;
@property (nonatomic, readonly) id<MTLDevice> device;
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLIOCommandQueueDescriptor *)descriptor
                                  error:(NSError **)error;
@end

NS_ASSUME_NONNULL_END

#endif // M3C_IO_QUEUE_H
